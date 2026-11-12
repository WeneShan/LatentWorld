import torch

from latentworld.sgm_graph_snapshot import (
    GraphFactDecoder,
    GraphSnapshotEncoder,
    _query_feature,
    balanced_fact_loss,
    snapshot_query_batch,
)


def _sample():
    return {
        "schema": "sgm_agent_graph_memory_v1",
        "graph": {
            "nodes": [
                {"key": "location 00", "type": "furniture", "category": "table",
                 "description": "wood table", "time_since_observed": 0,
                 "times_observed": 1, "time_since_state_change": 0,
                 "times_state_changed": 0},
                {"key": "object::cup::red cup", "type": "object", "category": "cup",
                 "description": "red cup", "time_since_observed": 0,
                 "times_observed": 1, "time_since_state_change": 0,
                 "times_state_changed": 0},
            ],
            "edges": [{"source": "location 00", "target": "object::cup::red cup",
                       "relation": "under", "prob": 1.0,
                       "time_since_observed": 0, "times_observed": 1,
                       "times_state_true": 1, "times_state_changed": 0,
                       "currently_true": True, "last_observed_state": True,
                       "time_since_state_change": 0}],
        },
    }


def test_snapshot_encoder_is_set_invariant_and_fixed_capacity():
    snapshot = _sample()
    permuted = {"graph": {"nodes": list(reversed(snapshot["graph"]["nodes"])),
                           "edges": list(reversed(snapshot["graph"]["edges"]))}}
    encoder = GraphSnapshotEncoder(slots=4, latent_dim=16, input_code_dim=4,
                                   width=16, heads=4, depth=1).eval()
    first = encoder(snapshot)
    second = encoder(permuted)
    assert first.shape == (1, 4, 16)
    assert torch.allclose(first, second, atol=1e-6)
    assert float(first.std()) > 0.0


def test_fact_query_does_not_contain_target_attributes():
    query_a = {"kind": "edge", "source": "a", "target": "b", "relation": "under",
               "attributes": [0.0] * 8, "attribute_mask": [0.0] * 8}
    query_b = dict(query_a, attributes=[1.0] * 8, attribute_mask=[1.0] * 8)
    assert torch.equal(_query_feature(query_a, 4), _query_feature(query_b, 4))


def test_balanced_fact_decoder_backward():
    snapshot = _sample()
    encoder = GraphSnapshotEncoder(slots=4, latent_dim=16, input_code_dim=4,
                                   width=16, heads=4, depth=1)
    decoder = GraphFactDecoder(latent_dim=16, input_code_dim=4, width=16, heads=4)
    latent = encoder(snapshot)
    queries = snapshot_query_batch(snapshot, snapshot["graph"]["nodes"],
                                   negative_edges=4, negative_nodes=2)
    loss, details = balanced_fact_loss(decoder, latent, queries)
    loss.backward()
    assert torch.isfinite(loss)
    assert details["presence"] >= 0.0
    assert len(queries) > 0
