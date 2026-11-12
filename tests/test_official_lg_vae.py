"""Direction/label, leakage boundary, masking and gradient tests for the adapter."""
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / '.deps/lg_vae'), str(ROOT / 'src')]
import pytest
import torch
from torch_geometric.data import Batch
from latentworld.lg_vae_sgm import graph_data, targets, build_model, loss_fn, GraphMetrics

torch.set_num_threads(1)


def row():
    return {'test_accessed': False, 'graph': {
        'nodes': [{'key': 'a', 'type': 'furniture'}, {'key': 'b', 'type': 'object'},
                  {'key': 'c', 'type': 'object'}],
        'edges': [{'source': 'a', 'target': 'b', 'relation': 'contains'},
                  {'source': 'a', 'target': 'c', 'relation': 'under'}]}}


def cfg():
    return dict(num_vecs=4, latent_dim=8, modulation=.05, width=16, layers=2, ds_dim=8)


def test_direction_and_relation_targets_survive_batching():
    data, _ = graph_data(row(), ['contains', 'under'], spectral=False)
    shorter = row()
    shorter['graph']['nodes'].pop()
    shorter['graph']['edges'].pop()
    data2, _ = graph_data(shorter, ['contains', 'under'], spectral=False)
    batch = Batch.from_data_list([data, data2])
    target = targets(batch)
    assert target.shape == (2, 3, 3)
    assert target[0, 0, 1] == 1 and target[0, 0, 2] == 2
    assert target[0, 1, 0] == 0  # not silently transposed
    assert target[1, 0, 1] == 1 and target[1, 0, 2] == 0
    assert torch.equal(data.edge_attr, torch.eye(2))


@pytest.mark.parametrize('bad', ['duplicate', 'self', 'test'])
def test_unsupported_data_fails_closed(bad):
    r = row()
    if bad == 'duplicate':
        r['graph']['edges'].append(dict(r['graph']['edges'][0], relation='under'))
    elif bad == 'self':
        r['graph']['edges'][0]['target'] = 'a'
    else:
        r['test_accessed'] = True
    with pytest.raises(ValueError):
        graph_data(r, ['contains', 'under'], spectral=False)


def test_metrics_do_not_hide_wrong_relations_or_edges_among_non_edges():
    true = torch.tensor([[0, 1, 2], [0, 0, 0], [0, 0, 0]])
    pred = true.clone()
    pred[0, 1] = 2  # wrong relation -> both FP and FN
    pred[2, 1] = 1  # invalid object->object also counted
    types = torch.tensor([3, 4, 4])
    metric = GraphMetrics()
    metric.add(pred, true, types, types)
    result = metric.result()
    assert result['all']['tp'] == 1
    assert result['all']['fp'] == 2 and result['all']['fn'] == 1
    assert result['whole_graph_accuracy'] == 0


def test_official_encoder_loss_has_connected_finite_gradients():
    data, _ = graph_data(row(), ['contains', 'under'], num_vecs=4)
    model = build_model(cfg(), ['contains', 'under'])
    loss, _ = loss_fn(model, Batch.from_data_list([data]), 1e-6)
    loss.backward()
    assert torch.isfinite(loss)
    for module in (model.encoder, model.decoder):
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert sum(float(g.abs().sum()) for g in grads) > 0


def test_decoder_requires_only_latents_and_is_row_permutation_equivariant():
    model = build_model(cfg(), ['contains', 'under']).eval()
    z = torch.randn(4, 8)
    batch = torch.zeros(4, dtype=torch.long)
    q = torch.tensor([.02])
    perm = torch.tensor([2, 0, 3, 1])
    with torch.no_grad():
        logits, node, mask, _ = model.decode(z, batch, q)
        other, other_node, other_mask, _ = model.decode(z[perm], batch, q)
    torch.testing.assert_close(other, logits[:, perm][:, :, perm], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(other_node, node[perm])
    assert not mask[0].diagonal().any()
    assert torch.equal(other_mask, mask[:, perm][:, :, perm])


def test_padding_is_excluded_from_official_decoder_loss_mask():
    model = build_model(cfg(), ['contains', 'under']).eval()
    with torch.no_grad():
        _, _, mask, node_mask = model.decode(
            torch.randn(5, 8), torch.tensor([0, 0, 0, 1, 1]), torch.tensor([.02, .03]))
    assert mask.sum() == 3 * 2 + 2 * 1
    assert not mask[1, 2, :].any() and not mask[1, :, 2].any()
    assert node_mask.sum() == 5
