import copy
import numpy as np
import pytest
import torch
from latentworld.joint_evidence import JointEvidenceMemory,ExactBelief,gate
from latentworld.joint_codec import CoHead
from latentworld.joint_discrete_flow import LocationModel,loss,sample


def context():
    return {'nodes':[{'id':f'L{i}','type':'furniture'} for i in range(4)],'edges':[]}
def inventory(): return [{'description':x,'category':'cup'} for x in ('A','B')]
def event(t,names):
    return {'event_id':str(t),'time':t,'location':'L0','exhaustive':True,'detection_probability':1.,
            'records':[dict(x,relation='under') for x in inventory() if x['description'] in names]}

def test_equal_edges_unequal_co():
    states=[]
    for seq in [('AB','AB','','','AB'),('AB','A','B','','AB')]:
        m=JointEvidenceMemory(context(),inventory(),[f'L{i}' for i in range(4)])
        for t,s in enumerate(seq,1): m.apply(event(t,s))
        states.append(m)
    assert states[0].snapshot()==states[1].snapshot()
    assert states[0].co_snapshot()!=states[1].co_snapshot()
    before=copy.deepcopy(states[0].co_snapshot())
    assert states[0].apply(event(5,'AB')) is False
    assert states[0].co_snapshot()==before
    assert states[0].co_snapshot()[0]['opportunities']==5
    with pytest.raises(ValueError): states[0].apply(event(5,'A'))


def test_local_absence_and_exact_filter():
    f=ExactBelief(); p=f.update(0,[False,False]).reshape(4,4)
    assert np.isclose(p.sum(),1.) and p[0].sum()==0 and p[:,0].sum()==0
    p=f.update(1,[True,False]).reshape(4,4)
    assert np.isclose(p.sum(),1.) and np.isclose(p[1].sum(),1.) and p[:,1].sum()==0


def test_co_head_role_equivariance():
    torch.manual_seed(41); h=CoHead(); z=torch.randn(9,48); b=torch.zeros(9,dtype=torch.long)
    idx=torch.tensor([[0,0],[1,1],[2,3]])
    a=h(z,b,idx); flipped=h(z,b,idx[[1,0,2]])
    assert torch.allclose(a[:,[0,2,1,3,4,5]],flipped,atol=1e-6)


def test_dfm_loss_grad_and_candidate_equivariance():
    torch.manual_seed(4); m=LocationModel(width=16,layers=1,heads=2)
    b={'memory':torch.randn(2,8,48),'mask':torch.ones(2,8,dtype=torch.bool),
       'objects':torch.tensor([[0,1],[0,1]]),'candidates':torch.tensor([[2,3,4,5],[2,3,4,5]]),
       'y':torch.tensor([[0,2],[1,3]])}
    v=loss(m,b); assert torch.isfinite(v); v.backward()
    assert m.input.weight.grad.norm()>0
    m.eval(); cond={k:b[k] for k in ('memory','mask','objects','candidates')}
    x=torch.tensor([[4,2],[1,4]]); t=torch.ones(2)*.3
    base=m(**cond,x=x,t=t); p=torch.tensor([2,0,3,1]); inv=torch.argsort(p)
    cond['candidates']=cond['candidates'][:,p]; xx=x.clone(); xx[x<4]=inv[x[x<4]]
    assert torch.allclose(m(**cond,x=xx,t=t)[:,:,inv],base,atol=1e-5)
    out=sample(m,b,8); assert out.shape==(2,2) and out.max()<4


def test_gate_fails_on_missing_probes():
    metric={'structure':{'dynamic':{'f1':1.},'whole_graph_accuracy':1.},'edge_tolerance':[1.]*3,
        'last_accuracy':1.,'co_tolerance':[1.]*4,'co_age_tolerance':1.,'co_known_accuracy':1.}
    assert not gate(metric,{})['passed']


def test_dfm_oracle_recovers_correlated_joint():
    from flow_matching.path import MixtureDiscreteProbPath
    from flow_matching.path.scheduler import PolynomialConvexScheduler
    from flow_matching.solver import MixtureDiscreteEulerSolver
    torch.manual_seed(11)
    def oracle(x,t):
        p=torch.zeros(len(x),2,3)
        for i in range(2):
            other=x[:,1-i]
            p[:,i,0]=torch.where(other==2,.5,(other==0).float())
            p[:,i,1]=torch.where(other==2,.5,(other==1).float())
        return torch.where((x==2)[...,None],p,F.one_hot(x,3).float())
    import torch.nn.functional as F
    path=MixtureDiscreteProbPath(PolynomialConvexScheduler(n=1.))
    solver=MixtureDiscreteEulerSolver(oracle,path,vocabulary_size=3)
    samples=solver.sample(x_init=torch.full((8192,2),2),step_size=1/64)
    histogram=torch.bincount(samples[:,0]*2+samples[:,1],minlength=4).float()/8192
    assert (histogram-torch.tensor([.5,0.,0.,.5])).abs().sum()/2<.04


def test_mask_padding_and_object_order():
    torch.manual_seed(123); model=LocationModel(width=16,layers=1,heads=2).eval()
    m=torch.randn(1,9,48); objects=torch.tensor([[0,1]]); candidates=torch.tensor([[2,3,4,5]])
    mask=torch.tensor([[True]*8+[False]]); x=torch.tensor([[4,2]]); t=torch.tensor([.4])
    a=model(m,objects,candidates,mask,x,t)
    modified=m.clone(); modified[:,8]=10000
    assert torch.allclose(a,model(modified,objects,candidates,mask,x,t),atol=1e-5)
    b=model(m,objects.flip(1),candidates,mask,x.flip(1),t)
    assert torch.allclose(a,b.flip(1),atol=1e-5)
