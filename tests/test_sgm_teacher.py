import pytest
import torch

from latentworld.sgm_teacher import (ARTIFACT_SCHEMA, SGMHiddenStateAdapter,
                                     SGMZOnlyDecoder, load_samples, query_loss,
                                     validate_sample)


def sample():
    return {
        "schema": ARTIFACT_SCHEMA,
        "split": "train",
        "scene": 0,
        "step": 1,
        "node_embeddings": torch.randn(5, 8),
        "edge_embeddings": torch.randn(4, 6),
        "node_meta": [
            {"index": 0, "type": "furniture", "label": "table",
             "category": "table", "description": "table", "reference": "location 00"}
        ] * 5,
        "queries": [{"subject": "red_cup", "category": "kitchen-cup",
                     "candidate_refs": ["location 00", "location 01"],
                     "labels": [1, 0], "sgm_scores": [.9, .1]}],
        "test_accessed": False,
    }


def test_artifact_contract_rejects_object_id():
    payload = sample()
    payload["node_meta"][0]["object_id"] = "private"
    with pytest.raises(ValueError):
        validate_sample(payload)


def test_adapter_is_set_permutation_invariant():
    torch.manual_seed(4)
    adapter = SGMHiddenStateAdapter(8, 6, slots=4, latent_dim=16, width=8, heads=2).eval()
    nodes = torch.randn(5, 8)
    edges = torch.randn(4, 6)
    original = adapter(nodes, edges)
    permuted = adapter(nodes[torch.tensor([2, 0, 4, 1, 3]), :],
                       edges[torch.tensor([3, 1, 0, 2]), :])
    assert torch.allclose(original, permuted, atol=1e-5, rtol=1e-5)


def test_z_only_decoder_and_kd_are_finite():
    torch.manual_seed(2)
    adapter = SGMHiddenStateAdapter(8, 6, slots=4, latent_dim=16, width=8, heads=2)
    decoder = SGMZOnlyDecoder(16, reference_dim=8, width=8, heads=2)
    row = sample()
    latent = adapter(row["node_embeddings"], row["edge_embeddings"])
    loss, details = query_loss(decoder, latent, row["queries"][0])
    assert torch.isfinite(loss)
    loss.backward()
    assert details["kd"] >= 0
    base = decoder.logits(latent, "red_cup", "kitchen-cup", ["location 00", "location 01"])
    zero = decoder.logits(torch.zeros_like(latent), "red_cup", "kitchen-cup",
                          ["location 00", "location 01"])
    assert base.shape == zero.shape == (1, 2)

