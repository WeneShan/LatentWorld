from copy import deepcopy
import numpy as np
import pytest
import torch
from latentworld.joint_task_flow import NativeMarginalHead, NativeTransitionFlow, joint_objective, public_condition
from latentworld.medium_data import pack
from latentworld.native_motion import forecasts, fit_motion


def test_motion_filter_causal_and_equivariant():
    pub=dict(objects=[dict(description='a',category='cup')],candidates=['desk','sink','box'],
             context=dict(nodes=[dict(type='furniture',id=s,category=s) for s in ('desk','sink','box')]),
             steps=[dict(observation=dict(location=s,exhaustive=True,detection_probability=1.,
                       records=[dict(description='a')] if i==0 else [])) for i,s in enumerate(['desk','desk'])],
             windows=[[0],[1]])
    motion=dict(trials={},moved={},sightings={},destinations={},rate=.0625)
    answer=forecasts(pub,motion)
    assert np.allclose(answer.sum(-1),1.)
    assert answer[0,0,0]==pytest.approx(.9375)
    assert answer[1,0,0]<.04
    other=deepcopy(pub)
    other['steps'][1]['observation']['location']='box'
    assert np.array_equal(forecasts(other,motion)[0],answer[0])
    other=deepcopy(pub)
    other['candidates']=['box','desk','sink']
    assert np.allclose(forecasts(other,motion),answer[:,:,[2,0,1]])


def test_motion_fit_rejects_evaluation_labels(tmp_path):
    with pytest.raises(ValueError,match='training households'):
        fit_motion([tmp_path/'val'/'123'/'native'])


def test_native_forecast_reaches_training_sampling_and_reordered_candidates():
    from train_joint_medium import draws
    torch.manual_seed(15)
    q,k=4,4
    prob=np.full((q,k),.01,dtype='float32')
    np.fill_diagonal(prob,.97)
    item=dict(z=torch.randn(8,3),object_indices=list(range(4,8)),candidate_indices=list(range(4)),
              public_query=[0,1,2,3],y=np.arange(q),teacher=prob,site_prior=prob)
    batch=pack([item]*4,q,'cpu',supervised=True,teacher=True,augment=True)
    assert torch.equal(batch['site_prior'].argmax(-1),batch['y'])
    condition=public_condition(batch)
    assert 'y' not in condition and 'teacher' not in condition
    model=NativeTransitionFlow(NativeMarginalHead(dim=11,width=8),dim=11,width=8,layers=1,heads=2,sites=k,budget=2)
    p=model.marginal(**condition).softmax(-1)
    assert torch.allclose(p,batch['site_prior'],atol=1e-6)
    loss=joint_objective(model,batch,'flow')
    loss.backward()
    assert torch.isfinite(loss) and model.net.read.weight.grad.abs().sum()>0
    first={k:v[:1] for k,v in condition.items()}
    x=draws(model,first,'flow',128,8)
    assert x.shape==(128,4) and np.mean(x==batch['y'][0].numpy())>.90
