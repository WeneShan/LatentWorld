import copy
import sys
from pathlib import Path

import torch
from torch_geometric.data import Batch, Data

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'.deps/lg_vae')]
from latentworld.bayesian_evidence import aggregate_factors, RelationBayesianEncoder, BayesianEvidenceCodec

torch.set_num_threads(1)


def facts():
    # Two relations share an endpoint. Zero support on the second relation is
    # meaningful negative evidence, not a missing edge.
    return Data(edge_index=torch.tensor([[0, 1], [2, 2]]), edge_labels=torch.tensor([0, 1]),
                history=torch.tensor([[2., 0., 1., 1.], [0., 3., 4., 0.]]),
                history_valid=torch.ones(2, dtype=torch.bool), num_nodes=4)


def test_precision_retains_repeated_evidence_and_ignores_zero_multiplicity():
    value = torch.tensor([[2., -1.], [99., 99.]])
    precision = torch.tensor([[1., 2.], [100., 100.]])
    receiver = torch.tensor([0, 0])
    for n in (1., 2., 10.):
        mean, logp = aggregate_factors(value, precision, torch.tensor([n, 0.]), receiver, 2)
        expected_p = 1 + n*precision[0]
        torch.testing.assert_close(logp[0].exp(), expected_p)
        torch.testing.assert_close(mean[0], n*precision[0]*value[0]/expected_p)
        assert torch.equal(mean[1], torch.zeros(2)) and torch.equal(logp[1], torch.zeros(2))


def test_gaussian_batch_equals_incremental_natural_parameters():
    torch.manual_seed(10)
    values, precision = torch.randn(6, 4), torch.rand(6, 4) + .1
    weights, receiver = torch.tensor([1., 2., 0., 4., 1., 3.]), torch.tensor([0, 1, 1, 0, 2, 0])
    mean, logp = aggregate_factors(values, precision, weights, receiver, 3)
    p, information = torch.ones(3, 4), torch.zeros(3, 4)
    for i in range(6):
        p[receiver[i]] += precision[i]*weights[i]
        information[receiver[i]] += precision[i]*weights[i]*values[i]
    torch.testing.assert_close(mean, information/p)
    torch.testing.assert_close(logp, p.log())


def test_relation_binding_and_edge_node_order_equivariance():
    torch.manual_seed(11)
    encoder = RelationBayesianEncoder(8, 2, 16).eval()
    z, data = torch.randn(4, 8), facts()
    mean, logp = encoder(z, data)
    reordered = data.clone()
    reordered.edge_index = data.edge_index[:, [1, 0]]
    for key in ('edge_labels', 'history', 'history_valid'):
        reordered[key] = data[key][[1, 0]]
    for actual, expected in zip(encoder(z, reordered), (mean, logp)):
        torch.testing.assert_close(actual, expected)
    perm = torch.tensor([2, 0, 3, 1])
    inverse = torch.argsort(perm)
    renamed = data.clone()
    renamed.edge_index = inverse[data.edge_index]
    for actual, expected in zip(encoder(z[perm], renamed), (mean[perm], logp[perm])):
        torch.testing.assert_close(actual, expected)
    # A disconnected node remains the prior. Swapping histories changes the
    # codes at the correct endpoints, rather than preserving only a global sum.
    assert torch.equal(mean[3], torch.zeros(4)) and torch.equal(logp[3], torch.zeros(4))
    swapped = data.clone()
    swapped.history = data.history.flip(0)
    changed, _ = encoder(z, swapped)
    assert not torch.allclose(changed[:2], mean[:2])


def test_batched_graphs_do_not_mix_and_empty_evidence_stays_prior():
    torch.manual_seed(12)
    encoder = RelationBayesianEncoder(8, 2, 16)
    z, data = torch.randn(4, 8), facts()
    batch = Batch.from_data_list([data, data.clone()])
    expected = encoder(z, data)
    actual = encoder(torch.cat([z, z]), batch)
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a[:4], e)
        torch.testing.assert_close(a[4:], e)
    data.history_valid.zero_()
    assert all(torch.equal(v, torch.zeros_like(v)) for v in encoder(z, data))


def test_multiplicity_changes_precision_without_replaying_cumulative_snapshot():
    torch.manual_seed(13)
    encoder = RelationBayesianEncoder(8, 2, 16)
    z, data = torch.randn(4, 8), facts()
    data.history[0, 0] = torch.log1p(torch.tensor(1.))
    mean1, precision1 = encoder(z, data)
    updated = data.clone()
    updated.history[0, 0] = torch.log1p(torch.tensor(10.))
    mean10, precision10 = encoder(z, updated)
    assert (precision10[[0, 2]] > precision1[[0, 2]]).all()
    torch.testing.assert_close(precision10[[1, 3]], precision1[[1, 3]])
    assert not torch.allclose(mean10, mean1)
    for a, b in zip(encoder(z, updated), (mean10, precision10)):
        torch.testing.assert_close(a, b)  # stateless snapshot encoding


def test_codec_gradients_and_latent_only_restore(tmp_path):
    from latentworld.lg_evidence import tensorize
    from latentworld.relation_evidence import annotate_trace
    from test_relation_evidence import context, event
    graph = {'nodes': [{'key': 'A', 'type': 'furniture'}, {'key': 'B', 'type': 'furniture'},
                       {'key': 'object::cups::cup', 'type': 'object'}],
             'edges': [{'source': 'A', 'target': 'object::cups::cup', 'relation': 'contains'}]}
    rows = [{'scene': 0, 'step': t, 'static_context': context(), 'observation': event(t),
             'test_accessed': False, 'graph': graph} for t in (1, 2)]
    cfg = {'num_vecs': 4, 'latent_dim': 4, 'modulation': 0., 'width': 16, 'layers': 2, 'ds_dim': 8}
    prepared = [tensorize(row, ['contains'], cfg, {}) for row in annotate_trace(rows)[1:]]
    data = Batch.from_data_list([row['data'] for row in prepared])
    model = BayesianEvidenceCodec(cfg, ['contains'], width=16)
    frozen = copy.deepcopy(model.base.state_dict())
    loss, _ = model.loss(data)
    loss.backward()
    assert torch.isfinite(loss)
    assert sum(p.grad.abs().sum() for p in model.evidence_encoder.parameters() if p.grad is not None) > 0
    assert all(p.grad is None for p in model.base.parameters())
    assert all(torch.equal(v, frozen[k]) for k, v in model.base.state_dict().items())
    model.eval()
    z, _ = model.encode(data)
    assert z.shape == (6, 8)  # 4 topology + 2 mean + 2 log precision
    a, b = data.edge_index
    prediction = model.attributes(z, data.batch, a, b, data.edge_labels)
    archive = {'z': z.detach(), 'q': data.q, 'batch': data.batch}
    torch.save(archive, tmp_path/'latent.pt')
    saved = torch.load(tmp_path/'latent.pt', weights_only=True)
    # Raw graph/evidence records are not inputs to either restored decoder.
    torch.testing.assert_close(model.attributes(saved['z'], saved['batch'], a, b, data.edge_labels), prediction)
    actual = model.decode(saved['z'], saved['batch'], saved['q'])
    expected = model.decode(z, data.batch, data.q)
    torch.testing.assert_close(actual[0], expected[0])
