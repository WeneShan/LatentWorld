import torch

from latentworld.sgm_graph_memory import (
    GraphMemoryDecoder,
    GraphMemoryTeacher,
    graph_query_batch,
    reconstruction_loss,
)


def _sample():
    context = {
        "nodes": [{"id": "house 00", "type": "house", "category": "house",
                   "description": "house"}],
        "edges": [],
    }
    row = {
        "schema": "sgm_agent_graph_memory_v1",
        "step": 1,
        "static_context": context,
        "observation": {"time": 1, "location": "location 00", "records": [
            {"description": "cup", "category": "cup", "relation": "under"}
        ]},
        "graph": {
            "nodes": [
                {"key": "house 00", "type": "house", "category": "house", "description": "house"},
                {"key": "object::cup::cup", "type": "object", "category": "cup", "description": "cup"},
            ],
            "edges": [{"source": "house 00", "target": "object::cup::cup",
                       "relation": "under", "prob": 1.0}],
        },
        "test_accessed": False,
    }
    return context, row


def test_recursive_graph_memory_and_decoder_backward():
    context, row = _sample()
    teacher = GraphMemoryTeacher(slots=4, latent_dim=16, input_code_dim=4,
                                 width=16, heads=4)
    decoder = GraphMemoryDecoder(latent_dim=16, input_code_dim=4, width=16, heads=4)
    memory = teacher.initialize(context)
    memory = teacher.update(memory, row)
    latent = teacher.latent(memory)
    queries = graph_query_batch(row, row["graph"]["nodes"], negative_edges=4)
    loss, details = reconstruction_loss(decoder, latent, queries)
    loss.backward()
    assert tuple(latent.shape) == (1, 4, 16)
    assert torch.isfinite(loss)
    assert details["presence"] >= 0
