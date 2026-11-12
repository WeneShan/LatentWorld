"""Guard the experimental contrast, hard-negative gradients and split boundary."""
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / '.deps/lg_vae'), str(ROOT / 'src')]
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch
from latentworld.lg_vae_sgm import hard_edge_loss, loss_fn, targets
from test_official_lg_vae import row, cfg, graph_data, build_model


def test_expanded_arm_changes_only_training_size():
    base = json.loads((ROOT / 'configs/lg_vae_sgm_full.json').read_text())
    large = json.loads((ROOT / 'configs/lg_vae_sgm_500.json').read_text())
    assert {k for k in base if base[k] != large[k]} == {'train_scenes'}
    assert large['train_scenes'] == 500 and set(base) == set(large)
    repair = json.loads((ROOT / 'configs/lg_vae_sgm_hard_edges.json').read_text())
    assert {k: repair[k] for k in base} == base
    assert set(repair) - set(base) == {'hard_edge_weight', 'hard_negatives_per_positive'}


def test_disabled_repair_exactly_matches_old_loss_and_gradients():
    data, _ = graph_data(row(), ['contains', 'under'], num_vecs=4)
    batch = Batch.from_data_list([data])
    model = build_model(cfg(), ['contains', 'under'])
    torch.manual_seed(83)
    logits, node, mask, _, posterior = model(batch, sample_posterior=True)
    expected = F.cross_entropy(logits[mask], targets(batch)[mask])
    expected = expected + F.cross_entropy(node, batch.x[:, 0]) + 1e-6 * posterior.kl().mean()
    expected.backward()
    grads = [None if p.grad is None else p.grad.clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    torch.manual_seed(83)
    actual, _ = loss_fn(model, batch, 1e-6)
    actual.backward()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for p, g in zip(model.parameters(), grads):
        assert (p.grad is None) == (g is None)
        if g is not None:
            torch.testing.assert_close(p.grad, g, rtol=0, atol=0)


def test_hard_loss_targets_false_edges_but_preserves_positive_supervision():
    # Pairs: positive, hard false edge, easy absent, masked pair.
    logits = torch.tensor([[[[0., 2.], [0., 3.], [4., 0.], [-10., 10.]]]], requires_grad=True)
    true = torch.tensor([[[1, 0, 0, 0]]])
    mask = torch.tensor([[[True, True, True, False]]])
    loss = hard_edge_loss(logits, true, mask)
    loss.backward()
    assert logits.grad[0, 0, 0, 1] < 0  # reinforce true relation
    assert logits.grad[0, 0, 1, 1] > 0  # suppress erroneous relation
    assert (logits.grad[0, 0, 2:] == 0).all()  # ignore easy/masked pairs
    huge_masked = logits.detach().clone()
    huge_masked[0, 0, 3] = torch.tensor([1e6, -1e6])
    torch.testing.assert_close(loss, hard_edge_loss(huge_masked, true, mask))


def test_hard_loss_handles_empty_or_complete_graphs():
    logits = torch.randn(2, 3, 3, 3, requires_grad=True)
    mask = (~torch.eye(3, dtype=torch.bool)).expand(2, 3, 3)
    labels = torch.stack([torch.zeros(3, 3, dtype=torch.long), torch.ones(3, 3, dtype=torch.long)])
    loss = hard_edge_loss(logits, labels, mask)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    assert (logits.grad[:, torch.arange(3), torch.arange(3)] == 0).all()


def test_expansion_seeds_do_not_overlap_existing_splits():
    path = ROOT / 'scripts/expand_sgm_graph_training.py'
    spec = importlib.util.spec_from_file_location('expand_sgm_graph_training', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    manifest = {'splits': {'train': [{'seed': 0}, {'seed': 1}],
                           'val': [{'seed': 2}], 'test': [{'seed': 4}]}}
    assert module.new_train_seeds(manifest, 5) == [3, 5, 6]
