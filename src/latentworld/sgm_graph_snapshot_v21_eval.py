"""Candidate-dictionary graph reconstruction, not simulator/NEP accuracy.

The dictionary is provided to the decoder as identity-only queries. Evaluation
enumerates all type-compatible edges in each scene dictionary, including hard
nonedges. Dictionary membership is NOT a prediction of node presence.
"""
from __future__ import annotations

import math
from collections import defaultdict

import torch

from .sgm_graph_snapshot_v21 import (
    GROUPS, NODE_FIELDS, EDGE_FIELDS, fact_key, graph_index, identity_query,
    label_queries, make_swap, pair_queries, paired_metrics, fingerprint,
)


def node_catalog(traces):
    catalog = {}
    for trace in traces:
        for snapshot in trace:
            for node in snapshot["graph"]["nodes"]:
                public = identity_query({**node, "kind": "node"})
                old = catalog.get(node["key"])
                # Location numbers are scene-local. Use each scene's metadata
                # when creating its dictionary; only type must be consistent.
                if old is not None and old["type"] != public["type"]:
                    raise ValueError("inconsistent type for canonical node key")
                catalog[node["key"]] = public
    return catalog


def relation_templates(traces):
    templates = set()
    for trace in traces:
        for snapshot in trace:
            nodes = {n["key"]: n for n in snapshot["graph"]["nodes"]}
            graph_index(snapshot)
            for edge in snapshot["graph"]["edges"]:
                templates.add((nodes[edge["source"]]["type"], edge["relation"], nodes[edge["target"]]["type"]))
    return sorted(templates)


def candidate_dictionary(trace, split_catalog, templates):
    """Fixed per scene across time. Extra node queries come from SAME split.

    No evaluation labels/attributes enter the network. This is dictionary-
    conditioned reconstruction, not discovery of unknown node names.
    """
    scene = node_catalog([trace])
    nodes = {**split_catalog, **scene}
    queries = [identity_query(nodes[key]) for key in sorted(nodes)]
    by_type = defaultdict(list)
    for key, node in sorted(scene.items()):
        by_type[node["type"]].append(key)
    for source_type, relation, target_type in templates:
        for source in by_type[source_type]:
            for target in by_type[target_type]:
                if source != target:
                    queries.append({"kind": "edge", "source": source, "target": target, "relation": relation})
    keys = {fact_key(q) for q in queries}
    for snapshot in trace:
        missing = set(graph_index(snapshot)) - keys
        if missing:
            raise ValueError(f"candidate schema omits {len(missing)} positive facts: {sorted(missing)[:3]}")
    return queries, nodes


class FactMetrics:
    def __init__(self):
        self.counts = {g: defaultdict(float) for g in ("all", "edge", *GROUPS)}

    def add(self, logits, batch):
        logits = logits.detach().float().cpu()
        target = batch.labels.bool()
        prediction = logits > 0
        for group, count in self.counts.items():
            mask = torch.tensor([group == "all" or (group == "edge" and g != "node") or g == group for g in batch.groups], dtype=torch.bool)
            s, p, t = logits[mask], prediction[mask], target[mask]
            count["queries"] += len(s)
            count["positives"] += int(t.sum())
            count["predicted_positive"] += int(p.sum())
            count["tp"] += int((p & t).sum())
            count["fp"] += int((p & ~t).sum())
            count["fn"] += int((~p & t).sum())
            count["logit_sum"] += float(s.sum())
            count["logit_sq_sum"] += float(s.square().sum())

    def report(self):
        out = {}
        for group, c in self.counts.items():
            n, tp, fp, fn = c["queries"], c["tp"], c["fp"], c["fn"]
            mean = c["logit_sum"] / n if n else 0.
            out[group] = {**dict(c), "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                          "precision": tp / (tp + fp) if tp + fp else None,
                          "recall": tp / (tp + fn) if tp + fn else None,
                          "positive_rate": c["predicted_positive"] / n if n else None,
                          "logit_mean": mean if n else None,
                          "logit_std": math.sqrt(max(0., c["logit_sq_sum"] / n - mean * mean)) if n else None}
        return out


class AttributeMetrics:
    def __init__(self):
        self.fields = defaultdict(lambda: defaultdict(float))

    def add(self, logits, batch):
        predicted = logits.detach().float().sigmoid().cpu()
        for kind, fields in (("node", NODE_FIELDS), ("edge", EDGE_FIELDS)):
            kinds = torch.tensor([q["kind"] == kind for q in batch.queries], dtype=torch.bool)
            for col, name in enumerate(fields):
                mask = kinds & batch.labels.bool() & batch.attribute_mask[:, col].bool()
                target, pred = batch.attributes[mask, col], predicted[mask, col]
                c = self.fields[kind + "." + name]
                c["support"] += len(target)
                c["absolute_error_sum"] += float((target - pred).abs().sum())
                c["target_sum"] += float(target.sum())
                c["target_sq_sum"] += float(target.square().sum())
                c["clipped"] += float(batch.clipped[mask, col].sum())
                if name in ("currently_true", "last_observed_state"):
                    c["boolean_correct"] += int(((pred > .5) == target.bool()).sum())

    def report(self):
        result = {}
        for name, c in self.fields.items():
            n = c["support"]
            variance = max(0., c["target_sq_sum"] / n - (c["target_sum"] / n) ** 2) if n else None
            result[name] = {**dict(c), "normalized_mae": c["absolute_error_sum"] / n if n else None,
                            "target_variance": variance, "constant_target": variance < 1e-10 if n else None,
                            "clipped_fraction": c["clipped"] / n if n else None}
            if "boolean_correct" in c:
                result[name]["boolean_accuracy"] = c["boolean_correct"] / n if n else None
        return result


def aggregate_pairs(metrics):
    valid = [m for m in metrics if m["queries"]]
    n = sum(m["queries"] for m in valid)
    return {"pairs": len(valid), "queries": n,
            **{key: sum(m[key] * m["queries"] for m in valid) / n if n else None
               for key in ("both_correct", "direction_correct", "margin")},
            "all_queries_correct_fraction": sum(m["all_correct"] for m in valid) / len(valid) if valid else None}


@torch.no_grad()
def evaluate(encoder, decoder, traces, split_catalog, templates, *, stride=5, chunk_size=512,
             seed=41, include_interventions=True, fixed_swaps=None):
    encoder.eval(); decoder.eval()
    meters = {name: FactMetrics() for name in ("normal", "zero", "foreign")}
    attributes = AttributeMetrics()
    pairs, slot_stds, catalog_hashes = [], [], []
    deltas = {name: [0., 0] for name in ("zero", "foreign")}
    snapshots = 0
    foreign_available = include_interventions and len(traces) > 1
    permutation_max_error = 0.
    for scene_i, trace in enumerate(traces):
        queries, nodes = candidate_dictionary(trace, split_catalog, templates)
        catalog_hashes.append(fingerprint(queries))
        for step in range(0, len(trace), stride):
            snapshot = trace[step]
            index = graph_index(snapshot)
            latent = encoder(snapshot)
            slot_stds.append(float(latent.std(dim=1, unbiased=False).mean()))
            variants, names = [latent], ["normal"]
            if include_interventions:
                variants.append(torch.zeros_like(latent)); names.append("zero")
            if foreign_available:
                foreign_trace = traces[(scene_i + 1) % len(traces)]
                variants.append(encoder(foreign_trace[min(step, len(foreign_trace) - 1)])); names.append("foreign")
            memory = torch.cat(variants, dim=0)
            for offset in range(0, len(queries), chunk_size):
                batch = label_queries(snapshot, queries[offset:offset + chunk_size], nodes, index=index)
                logits, attr = decoder(memory, batch.queries)
                attributes.add(attr[0], batch)
                for i, name in enumerate(names):
                    meters[name].add(logits[i], batch)
                    if i:
                        deltas[name][0] += float((logits[0] - logits[i]).square().sum())
                        deltas[name][1] += len(batch.queries)
                if offset == 0:
                    permuted = decoder.logits(latent.flip(1), batch.queries)[0]
                    permutation_max_error = max(permutation_max_error, float((permuted - logits[0]).abs().max()))
            swap = fixed_swaps[scene_i] if fixed_swaps is not None else make_swap(snapshot, seed=seed + scene_i * 10000 + step)
            if swap is not None:
                pair = pair_queries(snapshot, swap, kind="binding_swap")
                pair_logits = decoder.logits(torch.cat((latent, encoder(swap))), pair.queries)
                pairs.append(paired_metrics(pair_logits, pair))
            snapshots += 1
    return {"snapshots": snapshots, "candidate_catalog_hashes": catalog_hashes,
            "reconstruction": "identity-dictionary-conditioned; exhaustive TRAIN-typed edge candidates; threshold logit > 0",
            "normal": meters["normal"].report(),
            "zero": meters["zero"].report() if include_interventions else None,
            "foreign": meters["foreign"].report() if foreign_available else None,
            "intervention_logit_rms": {k: math.sqrt(v[0] / v[1]) if v[1] else None for k, v in deltas.items()},
            "paired_binding": aggregate_pairs(pairs),
            "unavailable_swap_snapshots": snapshots - len(pairs),
            "attributes": attributes.report(),
            "attribute_scope": "clipped normalized SGM statistics; this does not establish exact history/count retention",
            "slot_std_mean": sum(slot_stds) / len(slot_stds) if slot_stds else None,
            "slot_std_min": min(slot_stds) if slot_stds else None,
            "slot_permutation_max_logit_error": permutation_max_error}


def preflight_checks(report, config):
    f1 = report["normal"]["dynamic_edge"]["f1"]
    pair = report["paired_binding"]["both_correct"]
    return {"dynamic_edge_f1": f1 is not None and f1 >= config["preflight_min_dynamic_f1"],
            "paired_both_correct": pair is not None and pair >= config["preflight_min_pair_accuracy"],
            "nonempty_candidates": report["normal"]["dynamic_edge"]["queries"] > 0,
            "nonempty_pairs": report["paired_binding"]["pairs"] >= config["preflight_pairs"]}


def full_checks(report, config):
    normal = report["normal"]
    checks = {group + "_f1": normal[group]["f1"] is not None and normal[group]["f1"] >= config["min_" + group + "_f1"]
              for group in ("node", "edge", "dynamic_edge")}
    dyn = normal["dynamic_edge"]["f1"]
    for name in ("zero", "foreign"):
        other = report[name]
        score = other["dynamic_edge"]["f1"] if other else None
        checks[name + "_dynamic_f1_gap"] = dyn is not None and score is not None and dyn - score >= config["min_" + name + "_gap"]
    pair = report["paired_binding"]["both_correct"]
    checks["paired_both_correct"] = pair is not None and pair >= config["min_pair_accuracy"]
    checks["slot_std"] = report["slot_std_min"] is not None and report["slot_std_min"] >= config["min_slot_std"]
    checks["slot_set_invariance"] = report["slot_permutation_max_logit_error"] < 1e-4
    return checks
