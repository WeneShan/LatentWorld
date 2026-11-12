import torch

from latentworld.predictive_adapter import (
    HierarchicalMemoryDecoder,
    HierarchicalPredictiveAdapter,
    SCHEMA,
    kl_normal,
    memory_query_loss,
    validate_recursive_sample,
)


def _sample():
    return {
        "schema": SCHEMA,
        "scene": 0,
        "step": 1,
        "event_embeddings": torch.randn(4, 6),
        "event_meta": [
            {"subject": "red_cup", "category": "cup", "location_ref": "location 00", "relation": "under"},
            {"subject": "red_cup", "category": "cup", "location_ref": "location 01", "relation": "under"},
            {"subject": "blue_book", "category": "book", "location_ref": "location 00", "relation": "under"},
            {"subject": "blue_book", "category": "book", "location_ref": "location 02", "relation": "under"},
        ],
        "static_embeddings": torch.randn(3, 8),
        "static_meta": [
            {"type": "room", "category": "room", "reference": "room 00"},
            {"type": "furniture", "category": "table", "reference": "location 00"},
            {"type": "furniture", "category": "table", "reference": "location 01"},
        ],
        "queries": [{
            "subject": "red_cup", "category": "cup",
            "candidate_refs": ["location 00", "location 01", "location 02"],
            "labels": [1, 1, 0], "sgm_scores": [.9, .8, .1],
        }],
        "test_accessed": False,
    }


def test_recursive_adapter_and_decoder_are_finite():
    torch.manual_seed(3)
    row = _sample()
    validate_recursive_sample(row)
    adapter = HierarchicalPredictiveAdapter(8, 6, slots=8, fast_slots=4,
                                            latent_dim=16, width=8,
                                            reference_dim=4, heads=2)
    decoder = HierarchicalMemoryDecoder(16, width=8, reference_dim=4, heads=2)
    state = adapter(None, row["event_embeddings"], row["event_meta"],
                    row["static_embeddings"], row["static_meta"])
    loss, _ = memory_query_loss(decoder, state["memory"], row["queries"][0])
    total = loss + .01 * kl_normal(state["mean"], state["logvar"])
    assert state["memory"].shape == (8, 16)
    assert torch.isfinite(total)
    total.backward()
    assert adapter.fast_queries.grad is not None


def test_recursive_adapter_is_event_order_invariant():
    torch.manual_seed(5)
    row = _sample()
    adapter = HierarchicalPredictiveAdapter(8, 6, slots=8, fast_slots=4,
                                            latent_dim=16, width=8,
                                            reference_dim=4, heads=2).eval()
    first = adapter(None, row["event_embeddings"], row["event_meta"],
                    row["static_embeddings"], row["static_meta"])["mean"]
    order = torch.tensor([2, 0, 3, 1])
    second = adapter(None, row["event_embeddings"][order],
                     [row["event_meta"][i] for i in order.tolist()],
                     row["static_embeddings"], row["static_meta"])["mean"]
    assert torch.allclose(first, second, atol=1e-5, rtol=1e-5)
