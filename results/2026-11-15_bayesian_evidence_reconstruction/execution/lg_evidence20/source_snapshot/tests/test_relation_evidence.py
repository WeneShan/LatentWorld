import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'.deps/lg_vae')]
from latentworld.relation_evidence import EvidenceMemory, update_registry, annotate_trace, evidence_score


def test_score_is_evidence_based_and_unknown_is_not_zero_probability():
    assert evidence_score(0, 0) == .5
    assert evidence_score(10, 0) > evidence_score(1, 0) > evidence_score(1, 2)
    with pytest.raises(ValueError):
        evidence_score(-1, 0)


def context():
    return {'nodes': [{'id': 'A', 'type': 'furniture'}, {'id': 'B', 'type': 'furniture'}], 'edges': []}


def event(t=1, location='A', records=None, exhaustive=False):
    return {'event_id': f'{t}:{location}', 'time': t, 'location': location,
            'exhaustive': exhaustive, 'detection_probability': 1. if exhaustive else .75,
            'records': ([{'description': 'cup', 'category': 'cups', 'relation': 'contains'}]
                        if records is None else records)}


def test_duplicate_event_and_duplicate_description_are_not_extra_evidence():
    memory = EvidenceMemory(context())
    obs = event()
    obs['records'] *= 2
    assert memory.apply(obs)
    assert not memory.apply(obs)
    edge = memory.snapshot()['edges'][('A', 'object::cups::cup', 'contains')]
    assert edge == [1., 0., 0., 1.]
    conflict = copy.deepcopy(obs)
    conflict['records'] = []
    with pytest.raises(ValueError, match='Conflicting'):
        memory.apply(conflict)


def test_missing_detection_unknown_scope_and_elsewhere_do_not_imply_negative():
    memory = EvidenceMemory(context())
    memory.apply(event())
    memory.apply(event(2, records=[]))
    memory.apply(event(3, location='B'))
    assert memory.snapshot()['edges'][('A', 'object::cups::cup', 'contains')] == [1., 0., 2., 1.]
    memory.apply(event(4, records=[], exhaustive=True))
    assert memory.snapshot()['edges'][('A', 'object::cups::cup', 'contains')] == [1., 1., 0., 0.]
    # The relation record survives explicit negative evidence.
    assert len(memory.edges) == 2


def test_repeat_support_and_age_have_distinct_meanings():
    memory = EvidenceMemory(context())
    for t in range(1, 11):
        memory.apply(event(t))
    memory.apply(event(11, 'B', records=[]))
    assert memory.snapshot()['edges'][('A', 'object::cups::cup', 'contains')] == [10., 0., 1., 1.]


def test_bad_time_and_unjustified_exhaustive_flag_fail_closed():
    memory = EvidenceMemory(context())
    memory.apply(event(2))
    with pytest.raises(ValueError, match='Out-of-order'):
        memory.apply(event(1))
    bad = event(3, exhaustive=True)
    bad['detection_probability'] = .75
    with pytest.raises(ValueError, match='perfect detection'):
        memory.apply(bad)


def test_new_node_registry_is_prefix_only_and_description_based():
    old = ['A', 'B']
    new = update_registry(old, event())
    assert old == ['A', 'B'] and new == ['A', 'B', 'object::cups::cup']
    obs = event(2)
    obs['records'][0]['category'] = 'different-category'
    assert update_registry(new, obs) == new


def test_target_graph_cannot_silently_supply_future_identity():
    row = {'scene': 0, 'step': 1, 'static_context': context(), 'observation': event(),
           'test_accessed': False, 'graph': {
               'nodes': [{'key': 'A', 'type': 'furniture'}, {'key': 'B', 'type': 'furniture'},
                         {'key': 'object::cups::cup', 'type': 'object'},
                         {'key': 'future', 'type': 'object'}],
               'edges': [{'source': 'A', 'target': 'object::cups::cup', 'relation': 'contains'}]}}
    with pytest.raises(ValueError, match='registry'):
        annotate_trace([row])


def test_tensorization_preserves_distinct_histories_and_finite_gradients():
    import torch
    from torch_geometric.data import Batch
    from latentworld.lg_evidence import tensorize, EvidenceCodec
    torch.set_num_threads(1)
    graph = {'nodes': [{'key': 'A', 'type': 'furniture'}, {'key': 'B', 'type': 'furniture'},
                       {'key': 'object::cups::cup', 'type': 'object'}],
             'edges': [{'source': 'A', 'target': 'object::cups::cup', 'relation': 'contains'}]}
    rows = [{'scene': 0, 'step': t, 'static_context': context(), 'observation': event(t),
             'test_accessed': False, 'graph': graph} for t in range(1, 11)]
    cfg = {'num_vecs': 4, 'latent_dim': 4, 'modulation': 0., 'width': 16, 'layers': 2, 'ds_dim': 8}
    cache = {}
    prepared = [tensorize(r, ['contains'], cfg, cache) for r in annotate_trace(rows)[1:]]
    assert len(cache) == 1  # spectra may be shared; evidence inputs may not.
    assert prepared[0]['data'].history[0, 0] != prepared[-1]['data'].history[0, 0]
    model = EvidenceCodec(cfg, ['contains'])
    batch = Batch.from_data_list([prepared[0]['data'], prepared[-1]['data']])
    before = {k: v.clone() for k, v in model.base.state_dict().items()}
    model.train()
    loss, _ = model.loss(batch)
    loss.backward()
    grad = model.evidence_encoder.edge_features_embed.weight.grad
    assert torch.isfinite(loss) and grad[:, 1:].abs().sum() > 0
    assert all(p.grad is None for p in model.base.parameters())
    assert all(torch.equal(v, before[k]) for k, v in model.base.state_dict().items())


def test_conditional_flow_handles_birth_reordering_and_is_equivariant():
    import torch
    from latentworld.lg_evidence import NodeEvidenceFlow, transition_inputs, reorder_state, StateNormalizer
    torch.set_num_threads(1)
    old = torch.randn(3, 8)
    old[0, 1:] = 0
    keys, expanded, identities, obs = transition_inputs(['A', 'B'], event(), old, 1., ['contains'])
    assert expanded.shape == (4, 8) and identities[-1, 16] == 1
    torch.testing.assert_close(expanded[:3], old)
    model = NodeEvidenceFlow(8, 1, width=16, depth=1, heads=2).eval()
    noisy = torch.randn_like(expanded)
    tau = torch.tensor(.4)
    result = model.velocity(noisy, tau, expanded, identities, obs)
    perm = torch.tensor([0, 2, 3, 1])
    other = model.velocity(noisy[perm], tau, expanded[perm], identities[perm], obs)
    torch.testing.assert_close(other, result[perm], rtol=1e-4, atol=1e-5)
    reordered = reorder_state(expanded, keys, keys[::-1])
    torch.testing.assert_close(reordered[0], expanded[0])
    with pytest.raises(ValueError, match='Birth'):
        reorder_state(expanded, keys, keys + ['future'])
    loss, _ = model.loss(noisy, expanded, identities, obs)
    loss.backward()
    assert torch.isfinite(loss)
    norm = StateNormalizer(8)
    z, q = torch.randn(3, 8), torch.tensor([.03])
    z2, q2 = norm.unpack(norm.pack(z, q))
    torch.testing.assert_close(z, z2)
    torch.testing.assert_close(q, q2)


def test_whole_memory_metric_requires_structure_and_attributes():
    import torch
    from torch_geometric.data import Data, Batch
    sys.path.insert(0, str(ROOT/'scripts'))
    from train_lg_evidence_flow import Metrics
    data = Batch.from_data_list([Data(x=torch.tensor([[3.], [4.]]),
        edge_index=torch.tensor([[0], [1]]), edge_labels=torch.tensor([0]),
        history=torch.tensor([[torch.log1p(torch.tensor(2.)), 0., 0., 1.]]),
        history_valid=torch.tensor([True]), q=torch.tensor(.1), num_nodes=2)])
    class Perfect:
        def decode(self, z, batch, q):
            logits = torch.zeros(1, 2, 2, 2)
            logits[..., 0] = 10
            logits[0, 0, 1] = torch.tensor([0., 10.])
            node = torch.nn.functional.one_hot(torch.tensor([3, 4]), 5).float()
            return logits, node, None, None
        def attributes(self, *args):
            result = data.history.clone()
            result[:, 3] = 10.
            return result
    model = Perfect()
    metric = Metrics()
    metric.add(model, torch.zeros(2, 8), torch.tensor([.1]), data)
    assert metric.result()['whole_memory_accuracy'] == 1.
    original = model.attributes
    def wrong(*args):
        result = original(*args)
        result[:, 0] = torch.log1p(torch.tensor(5.))
        return result
    model.attributes = wrong
    metric = Metrics()
    metric.add(model, torch.zeros(2, 8), torch.tensor([.1]), data)
    assert metric.result()['structure']['whole_graph_accuracy'] == 1.
    assert metric.result()['whole_memory_accuracy'] == 0.
