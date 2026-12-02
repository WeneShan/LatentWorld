import itertools
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from flow_matching.loss import MixturePathGeneralizedKL
from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler

from latentworld.routine_flow import MASK_TIME_MAX
from latentworld.routine_jump_flow import coupled_event_loss, event_loss, quartet_logits, sample_common, sample_coupled
from latentworld.routine_pair_flow import PairRoutineForecaster, pack_pairs, pair_objects, sample_pairs


def test_event_estimator_preserves_generalized_kl_and_gradient(monkeypatch):
    model = PairRoutineForecaster(8, 4).double()
    # Make the mark law independent of clock time so integration over time is exact below.
    with torch.no_grad():
        model.strength[0].weight[:, 0].zero_()
    torch.manual_seed(12)
    condition = tuple(v.expand(2, *v.shape[1:]) for v in (
        torch.randn(1,4,2,dtype=torch.double), torch.randn(1,4,2,8,dtype=torch.double),
        torch.zeros(1,dtype=torch.double), torch.randn(1,4,4,2,2,dtype=torch.double)))
    y = torch.tensor([[1,2], [1,2]])
    empty = torch.full_like(y, 4)
    logits = model(condition, empty, torch.zeros(2,dtype=torch.double))
    monkeypatch.setattr(torch, 'randint', lambda *args, **kwargs: torch.arange(2))
    # The derivative in the time-input weight is linear in t at this checkpoint.
    monkeypatch.setattr(torch, 'rand', lambda n, **kwargs: torch.full((n,), 4/9, dtype=torch.double))
    estimated = event_loss(model, condition, y, logits)
    gkl = MixturePathGeneralizedKL(MixtureDiscreteProbPath(PolynomialConvexScheduler(n=1.0)))
    total = 0
    for time in (MASK_TIME_MAX * (1-1/math.sqrt(3))/2, MASK_TIME_MAX * (1+1/math.sqrt(3))/2):
        t = torch.full((2,), time, dtype=torch.double)
        for state in itertools.product((False, True), repeat=2):
            xt = torch.where(torch.tensor(state), y, empty)
            prob = time**sum(state) * (1-time)**(2-sum(state))
            padded = F.pad(model(condition, xt, t), (0,1), value=-1e9)
            total += 0.5 * prob * gkl(padded, y, xt, t)
    torch.testing.assert_close(estimated, total)
    for loss_grad, ref_grad in zip(torch.autograd.grad(estimated, model.strength.parameters()),
                                   torch.autograd.grad(total, model.strength.parameters())):
        torch.testing.assert_close(loss_grad, ref_grad)


def test_common_endpoint_uses_all_six_edges_and_tracks_object_order():
    torch.manual_seed(19)
    unary = torch.randn(3,4,2, requires_grad=True)
    directed = torch.randn(3,4,4,2,2, requires_grad=True)
    symmetric = (directed + directed.permute(0,2,1,4,3)) / 2
    cond = unary, torch.zeros(3,4,2,4), torch.zeros(3), symmetric
    logits = quartet_logits(cond)
    bits = torch.tensor(list(itertools.product((0,1), repeat=4)))
    for state, col in zip(bits.tolist(), logits.T):
        expected = sum(unary[:,i,b] for i,b in enumerate(state))
        expected += sum(symmetric[:,i,j,state[i],state[j]] for i,j in itertools.combinations(range(4),2))
        torch.testing.assert_close(col, expected)
    order = torch.tensor([[2,0,1,3], [1,3,0,2], [0,1,3,2]])
    permuted_ids = (bits[:,order] * torch.tensor([8,4,2,1])).sum(-1).T
    torch.testing.assert_close(quartet_logits(pair_objects(cond, order)).gather(1, permuted_ids), logits)
    model = PairRoutineForecaster(4,4)
    y = torch.tensor([[0,3],[1,1],[2,1]])
    empty_logits = model(cond, torch.full_like(y,4), torch.zeros(3))
    coupled_event_loss(model, cond, y, empty_logits).backward()
    assert torch.isfinite(unary.grad).all() and directed.grad.abs().sum() > 0


def test_sampled_jump_routes_restore_the_original_quartet_and_count_work():
    seq = torch.tensor([[1,0,1,0], [0,1,1,0]])
    unary = (1-F.one_hot(seq,2)).float() * 1000
    cond = (unary, seq[...,None,None], torch.zeros(2), torch.zeros(2,4,4,2,2))
    work = []

    def denoise(condition, x, t):
        work.append(len(x))
        return F.one_hot(pack_pairs(condition[1][:,:,0,0]),4).float() * 1000

    def draw():
        return sample_coupled(denoise, cond, 513, 'flow', generator=torch.Generator().manual_seed(957),
                              return_separate_counts=True)

    samples, counts = draw()
    is_separate = (torch.from_numpy(samples) == seq[:,None]).all(-1)
    is_common = (torch.from_numpy(samples) == (1-seq[:,None])).all(-1)
    assert (is_separate | is_common).all() and is_separate.sum(1).tolist() == counts
    assert all(0.4 < x/513 < 0.6 for x in counts)
    assert sum(work) == 2 * sum(counts)
    assert (samples == draw()[0]).all()
    with pytest.raises(ValueError):
        sample_coupled(denoise, cond, 0, 'flow')


def test_enumerated_endpoint_laws_match_both_samplers_and_the_planners_bit_order(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    from audit_routine_jump_distribution import endpoint_probabilities

    torch.manual_seed(312)
    model = PairRoutineForecaster(4,4).eval()
    edges = torch.randn(1,4,4,2,2)
    cond = (torch.randn(1,4,2), torch.randn(1,4,2,4), torch.zeros(1),
            (edges+edges.permute(0,2,1,4,3))/2)
    for algorithm in ('ar','flow'):
        separate, common = endpoint_probabilities(model,cond,algorithm,12)
        for sampler, law in [(sample_pairs,separate), (sample_common,common)]:
            x = sampler(model,cond,16384,algorithm,generator=torch.Generator().manual_seed(85))[0]
            observed = np.bincount(x @ (1 << np.arange(4)),minlength=16) / len(x)
            np.testing.assert_allclose(observed,law[0],atol=0.014,rtol=0)
