import copy
import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest
import torch

from latentworld.sgm_graph_snapshot_v21 import (
    GraphSnapshotEncoder, GraphFactDecoder, FactBatch, SCHEMA, fact_key,
    graph_index, graph_records, identity_query, record_feature, query_feature,
    training_batch, grouped_fact_loss, make_swap, pair_queries, paired_metrics,
    paired_loss, label_queries,
)
from latentworld.sgm_graph_snapshot_v21_eval import (
    node_catalog, relation_templates, candidate_dictionary, evaluate, preflight_checks,
    full_checks, FactMetrics,
)

torch.set_num_threads(1)


def snapshot(extra_nodes=0):
    nodes = [{"key": "L" + str(i), "type": "furniture", "category": "table", "description": "table"} for i in range(3)]
    nodes += [{"key": "object" + str(i), "type": "object", "category": "cup", "description": "cup", "times_observed": 14} for i in range(2 + extra_nodes)]
    nodes += [{"key": "room", "type": "room", "category": "kitchen", "description": "kitchen"}]
    edges = [{"source": "L0", "target": "object0", "relation": "under", "last_observed_state": False, "times_observed": 12},
             {"source": "L1", "target": "object1", "relation": "under", "last_observed_state": True},
             {"source": "room", "target": "L0", "relation": "contains"}]
    return {"graph": {"nodes": nodes, "edges": edges}}


def models():
    torch.manual_seed(7)
    return (GraphSnapshotEncoder(slots=4, latent_dim=16, width=16, heads=2, depth=1, input_code_dim=4),
            GraphFactDecoder(latent_dim=16, width=16, heads=2, input_code_dim=4))


def test_every_positive_edge_receives_gradient_even_after_many_nodes():
    s = snapshot(extra_nodes=100)
    batch = training_batch(s, node_catalog([[s]]), seed=1)
    assert int(batch.labels.sum()) == len(graph_index(s))
    logits = torch.zeros(len(batch.queries), requires_grad=True)
    loss, details = grouped_fact_loss(logits, torch.zeros(len(logits), 8), batch, attribute_weight=0.)
    loss.backward()
    positive_edges = [i for i, q in enumerate(batch.queries) if q["kind"] == "edge" and batch.labels[i]]
    assert len(positive_edges) == 3
    assert all(logits.grad[i] < 0 for i in positive_edges)
    assert details["dynamic_edge_positive"] == 2


def test_negative_types_relation_false_negatives_and_order_independence():
    s = snapshot(); catalog = node_catalog([[s]])
    b = training_batch(s, catalog, seed=4)
    existing = graph_index(s)
    for p, n in b.rank_pairs:
        a, z = b.queries[p], b.queries[n]
        assert b.labels[p] == 1 and b.labels[n] == 0
        assert z["relation"] == a["relation"]
        assert fact_key(z) not in existing
        for role in ("source", "target"):
            assert catalog[a[role]]["type"] == catalog[z[role]]["type"]
    # Retained but last-observed-false edge is still positive Agent memory.
    historical = ("edge", "L0", "object0", "under")
    assert b.labels[[fact_key(q) for q in b.queries].index(historical)] == 1
    logits, attrs = torch.randn(len(b.queries)), torch.randn(len(b.queries), 8)
    perm = torch.randperm(len(logits)); inverse = torch.argsort(perm)
    shuffled = FactBatch([b.queries[i] for i in perm], b.labels[perm], b.attributes[perm], b.attribute_mask[perm],
                         b.clipped[perm], [b.groups[i] for i in perm], [(int(inverse[p]), int(inverse[n])) for p, n in b.rank_pairs])
    assert torch.allclose(grouped_fact_loss(logits, attrs, b)[0], grouped_fact_loss(logits[perm], attrs[perm], shuffled)[0])
    assert len({fact_key(q) for q in b.queries}) == len(b.queries)


def test_query_has_no_answers_and_shares_record_identity():
    s = snapshot()
    batch = training_batch(s, node_catalog([[s]]), seed=0)
    for q in batch.queries:
        assert not {"label", "attributes", "attribute_mask", "currently_true", "last_observed_state"} & set(q)
    for record in graph_records(s):
        q = identity_query(record)
        assert torch.equal(record_feature(record, 4)[:20], query_feature(q, 4)[:20])
        assert torch.equal(query_feature(q, 4), query_feature({**q, "label": 1, "times_observed": 1000}, 4))


def test_binding_swap_preserves_counts_degrees_and_original():
    a = snapshot(); before = copy.deepcopy(a)
    b = make_swap(a, seed=7)
    assert a == before and b is not None
    assert b["augmentation"]["eligible_for_flow_target"] is False
    assert a["graph"]["nodes"] == b["graph"]["nodes"]
    for field in ("source", "target", "relation"):
        assert Counter(e[field] for e in a["graph"]["edges"]) == Counter(e[field] for e in b["graph"]["edges"])
    assert len(set(graph_index(a)) ^ set(graph_index(b))) == 4
    pair = pair_queries(a, b, kind="binding_swap")
    assert len(pair.queries) == 4
    assert torch.equal(pair.labels[0], 1 - pair.labels[1])
    constant = torch.randn(1, 4).expand(2, -1)
    assert paired_metrics(constant, pair)["both_correct"] == 0
    assert paired_metrics(torch.zeros(2, 4), pair)["both_correct"] == 0
    perfect = (pair.labels * 2 - 1) * 5
    assert paired_metrics(perfect, pair)["both_correct"] == 1
    assert paired_loss(perfect, pair) < paired_loss(constant, pair)


def test_empty_groups_no_negative_or_pair_do_not_pass():
    s = {"graph": {"nodes": [{"key": "A", "type": "object"}], "edges": []}}
    b = training_batch(s, node_catalog([[s]]), seed=0)
    loss, detail = grouped_fact_loss(torch.zeros(1, requires_grad=True), torch.zeros(1, 8), b)
    assert torch.isfinite(loss)
    loss.backward()
    assert detail["dynamic_edge_positive"] == 0
    assert make_swap(s, seed=0) is None
    pair = pair_queries(s, s)
    assert paired_metrics(torch.empty(2, 0), pair)["both_correct"] is None
    empty = label_queries(s, [], {})
    assert grouped_fact_loss(torch.empty(0, requires_grad=True), torch.empty(0, 8), empty)[0] == 0


def test_records_slots_and_query_permutations_are_sets():
    encoder, decoder = models(); encoder.eval(); decoder.eval()
    s = snapshot(); shuffled = copy.deepcopy(s)
    shuffled["graph"]["nodes"].reverse(); shuffled["graph"]["edges"].reverse()
    batch = training_batch(s, node_catalog([[s]]), seed=4)
    latent = encoder(s)
    assert torch.allclose(latent, encoder(shuffled), atol=1e-5)
    logits = decoder.logits(latent, batch.queries)
    assert torch.allclose(logits, decoder.logits(latent.flip(1), batch.queries), atol=1e-5)
    assert torch.allclose(logits.flip(1), decoder.logits(latent, list(reversed(batch.queries))), atol=1e-5)
    loss, _ = grouped_fact_loss(*[x[0] for x in decoder(latent, batch.queries)], batch)
    loss.backward()
    assert encoder.cross.in_proj_weight.grad.abs().sum() > 0
    with pytest.raises(ValueError): encoder(s, record_dropout=.1)


def test_dictionary_exhaustive_legal_nonedges_and_clipping_report():
    s = snapshot(); catalog = node_catalog([[s]])
    templates = relation_templates([[s]])
    queries, nodes = candidate_dictionary([s], catalog, templates)
    keys = {fact_key(q) for q in queries}
    assert set(graph_index(s)) <= keys
    assert ("edge", "L2", "object0", "under") in keys
    assert not any(q.get("relation") == "connected" for q in queries)
    encoder, decoder = models()
    report = evaluate(encoder, decoder, [[s]], catalog, templates, chunk_size=8)
    assert report["foreign"] is None
    assert report["normal"]["dynamic_edge"]["queries"] == 6
    assert report["attributes"]["node.times_observed"]["clipped_fraction"] == 1
    assert report["slot_permutation_max_logit_error"] < 1e-5
    config = json.loads((Path(__file__).parents[1] / "configs/sgm_agent_graph_snapshot_teacher_v2_1.json").read_text())
    assert not all(preflight_checks(report, config).values())
    assert not full_checks(report, config)["foreign_dynamic_f1_gap"]
    perfect = FactMetrics()
    batch = label_queries(s, queries, nodes)
    perfect.add(batch.labels * 2 - 1, batch)
    assert perfect.report()["dynamic_edge"]["f1"] == 1


def test_protocol_rejects_legacy_resume_and_full_without_preflight():
    path = Path(__file__).parents[1] / "scripts/train_sgm_graph_snapshot_teacher_v21.py"
    spec = importlib.util.spec_from_file_location("teacher_v21", path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    with pytest.raises(ValueError): module.verify_checkpoint({"schema": "sgm_agent_graph_snapshot_teacher_v2"}, "hash")
    with pytest.raises(ValueError): module.verify_checkpoint({"schema": SCHEMA, "protocol_hash": "hash", "stage": "full"}, "hash")
    module.verify_checkpoint({"schema": SCHEMA, "protocol_hash": "hash", "stage": "preflight"}, "hash")
    config = {"slots": 4, "latent_dim": 16, "width": 16, "input_code_dim": 4, "heads": 2, "depth": 1, "lr": .001, "weight_decay": 0.}
    a = module.build_models(config, 41, torch.device("cpu"))[0]
    b = module.build_models(config, 42, torch.device("cpu"))[0]
    c = module.build_models(config, 42, torch.device("cpu"))[0]
    assert not torch.equal(a.slot_queries, b.slot_queries)
    assert torch.equal(b.slot_queries, c.slot_queries)


def test_failed_preflight_stops_pipeline_before_full_training(tmp_path, monkeypatch):
    import sys
    path = Path(__file__).parents[1] / "scripts/train_sgm_graph_snapshot_teacher_v21.py"
    spec = importlib.util.spec_from_file_location("teacher_pipeline", path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    config_path = path.parents[1] / "configs/sgm_agent_graph_snapshot_teacher_v2_1.json"
    out = tmp_path / "output"
    monkeypatch.setattr(sys, "argv", [str(path), "--artifacts", str(tmp_path / "data"), "--output", str(out), "--config", str(config_path)])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "mock-only-no-GPU-used")
    monkeypatch.setattr(module, "load_split", lambda *a: ([[snapshot()] for _ in range(8)], []))
    monkeypatch.setattr(module, "audit_split", lambda *a: {"mock_audit": True})
    calls = []
    def fake_stage(stage, *args):
        calls.append(stage)
        return None, None, None, {"mock_report": True}, {"paired_both_correct": False}
    monkeypatch.setattr(module, "run_stage", fake_stage)
    assert module.main() == 2
    assert calls == ["preflight"]
    gate = json.loads((out / "gate.json").read_text())
    assert gate["full_training_started"] is False and gate["flow_authorized"] is False
    torch.set_num_threads(1)
