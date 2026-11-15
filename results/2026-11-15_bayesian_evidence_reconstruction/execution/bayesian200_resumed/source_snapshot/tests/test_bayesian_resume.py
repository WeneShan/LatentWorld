import copy
import random
import sys
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch, Data

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'src'), str(ROOT/'.deps/lg_vae')]
from train_bayesian_evidence import optimize_evidence_batch, restore_sampler, resume_contract
from latentworld.bayesian_evidence import BayesianEvidenceCodec

torch.set_num_threads(1)


def graph(evidence):
    return Data(base_z=torch.randn(3, 4), num_nodes=3,
                edge_index=torch.tensor([[0], [2]]), edge_labels=torch.tensor([0]),
                history=torch.tensor([[.693147, 0., 0., 1.]]),
                history_valid=torch.tensor([evidence]))


def model():
    return BayesianEvidenceCodec(dict(num_vecs=4, latent_dim=4, modulation=0.,
                                      width=16, layers=2, ds_dim=8), ['contains'], width=16)


def test_empty_batch_does_not_change_parameters_or_adam_state():
    codec = model()
    optimizer = torch.optim.AdamW([p for p in codec.parameters() if p.requires_grad], lr=.001)
    assert optimize_evidence_batch(codec, Batch.from_data_list([graph(True)]), optimizer) is not None
    before = copy.deepcopy(codec.state_dict())
    optimizer_before = copy.deepcopy(optimizer.state_dict())
    data = Batch.from_data_list([graph(False), graph(False)])
    # Reproduces the exact boundary condition that crashed the original runner.
    loss, _ = codec.loss(data)
    assert not loss.requires_grad
    assert optimize_evidence_batch(codec, data, optimizer) is None
    for key, value in codec.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    after = optimizer.state_dict()
    assert after['param_groups'] == optimizer_before['param_groups']
    for pid, state in optimizer_before['state'].items():
        for key, value in state.items():
            torch.testing.assert_close(after['state'][pid][key], value, rtol=0, atol=0)


def test_mixed_batch_with_evidence_still_trains():
    codec = model()
    optimizer = torch.optim.AdamW([p for p in codec.parameters() if p.requires_grad], lr=.001)
    before = codec.attribute_head[-1].weight.detach().clone()
    result = optimize_evidence_batch(codec, Batch.from_data_list([graph(False), graph(True)]), optimizer)
    assert result is not None and result[2] > 0
    assert not torch.equal(before, codec.attribute_head[-1].weight)
    assert all(p.grad is None for p in codec.base.parameters())


def test_legacy_sampler_replay_matches_original_sequence():
    original = random.Random(41)
    pool = [{'i': i} for i in range(8000)]
    for _ in range(13500):
        original.sample(pool, 2)
    resumed = random.Random(41)
    assert restore_sampler(resumed, {'update': 13500}, 8000, 2) == (13500, 0)
    for _ in range(100):
        assert original.sample(pool, 2) == resumed.sample(pool, 2)


def test_new_sampler_state_preserves_skipped_attempts():
    original = random.Random(41)
    for _ in range(10):
        original.sample(range(20), 2)
    resumed = random.Random(99)
    checkpoint = {'update': 9, 'attempted_batches': 10, 'empty_batches_skipped': 1,
                  'sampler_rng': original.getstate()}
    assert restore_sampler(resumed, checkpoint, 20, 2) == (10, 1)
    assert original.sample(range(20), 2) == resumed.sample(range(20), 2)


def test_resume_refuses_different_data_or_model_contract():
    protocol = {'config': {'ae_updates': 40000}, 'source_checkpoint_sha256': 'base',
        'base_config': {}, 'relations': ['contains'], 'representation': {'dim': 48},
        'optimizer': {'lr': .0002}, 'loss': 'fixed', 'selection': 'fixed', 'tolerance': {'count': .5},
        'code_sha256': {key: 'same' for key in ('src/latentworld/bayesian_evidence.py',
                       'src/latentworld/lg_evidence.py', 'src/latentworld/relation_evidence.py')}}
    checkpoint = {'protocol': copy.deepcopy(protocol), 'update': 13500}
    audit = {'files': {'scene.pt': 'original'}}
    resume_contract(checkpoint, protocol, audit, audit)
    with pytest.raises(ValueError, match='data changed'):
        resume_contract(checkpoint, protocol, audit, {'files': {'scene.pt': 'modified'}})
    protocol['optimizer']['lr'] = .01
    with pytest.raises(ValueError, match='contract'):
        resume_contract(checkpoint, protocol, audit, audit)
