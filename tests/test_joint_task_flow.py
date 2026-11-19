from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_joint_benchmark import condition_batch
from joint_task_evaluation import score
from latentworld.joint_benchmark import configurations, report_distribution
from latentworld.joint_task_flow import MarginalHead, JointCorrection, joint_objective, draw, public_condition, coverage_loss


def fixture_row():
    return dict(z=torch.randn(13,48), object_indices=list(range(8,12)), candidate_indices=list(range(8)),
                label={'target_locations':[7,1,0,3]}, teacher=torch.eye(8)[[7,1,0,3]])


def test_matching_candidate_object_permutations_and_inference_boundary():
    row = fixture_row()
    b = condition_batch([row]*8,'cpu',augment=True,include_teacher=True)
    assert torch.equal(b['y'],b['teacher'].argmax(-1))
    for i in range(8):
        sources = b['objects'][i]-8
        original = torch.tensor(row['label']['target_locations'])[sources]
        assert torch.equal(b['candidates'][i][b['y'][i]],original)
    clean = {k:row[k] for k in ('z','object_indices','candidate_indices')}
    assert set(condition_batch([clean],'cpu',include_targets=False)) == set(public_condition(b))


@pytest.mark.parametrize('method',['ar','flow'])
def test_generator_endpoint_gradient_and_marginal_anchor(method):
    torch.manual_seed(41)
    b = condition_batch([fixture_row() for _ in range(4)],'cpu')
    model = JointCorrection(MarginalHead(16),width=16,layers=1)
    public = public_condition(b)
    x = torch.full_like(b['y'],8)
    # Check the constraint even if the joint output is no longer zero-initialized.
    torch.nn.init.normal_(model.net.read.weight)
    torch.testing.assert_close(model(**public,x=x,t=torch.rand(4)),model.marginal(**public))
    value = joint_objective(model,b,method)
    value.backward()
    assert torch.isfinite(value) and model.net.read.weight.grad.abs().sum()>0
    assert all(p.grad is None for p in model.marginal.parameters())
    draws = draw(model,public,method,4)
    assert draws.shape==x.shape and ((draws>=0)&(draws<8)).all()


def test_coverage_loss_matches_explicit_conditioning():
    model = JointCorrection(MarginalHead(16),width=16,layers=1)
    y = torch.tensor([[0,0,1,3],[4,5,6,7]])
    h = torch.tensor([2,0])
    logits = torch.randn(2,4,8,requires_grad=True)
    losses=[]
    for i in range(2):
        visible = y[i,torch.arange(4)!=h[i]]
        s = model.subsets[model.subsets[:,visible].all(1)]
        p = logits[i,h[i]].softmax(-1)
        mass = (s*p).sum(-1)
        losses.append(torch.where(s[:,y[i,h[i]]],-mass.log(),-(1-mass).log()).mean())
    actual=coverage_loss(logits,y,h,model.subsets)
    torch.testing.assert_close(actual,torch.stack(losses).mean())
    actual.backward()
    assert logits.grad[0,0].abs().sum()==0


def test_scores_match_original_benchmark():
    rng=np.random.default_rng(7)
    p=rng.dirichlet(np.ones(4096))
    oracle=rng.dirichlet(np.ones(4096))
    truth=[1,2,2,6]
    row=dict(scene=1,step=10,family='paired',label=dict(target_locations=truth,oracle_joint=oracle))
    s=score(row,p)
    ref=report_distribution(p,oracle,truth,configurations(),8,[2,3,4])
    assert s['accuracy']==ref['marginal_accuracy']
    assert s['joint_brier']==pytest.approx(ref['joint_brier'])
    for b in (2,3,4):
        assert s[f'expected{b}']==pytest.approx(ref['search'][str(b)]['expected_success'])
        assert s[f'actual{b}']==ref['search'][str(b)]['success']
