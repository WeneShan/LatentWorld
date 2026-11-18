import copy
import numpy as np
import pytest
import torch
from latentworld.joint_benchmark import (hypotheses,marginalize,JointOracle,WindowEvidence,
                                        configurations,product_joint,report_distribution,unbiased_sample_brier)
from latentworld.joint_pair_codec import WindowHead
from latentworld.joint_discrete_flow import LocationModel,loss,sample


def test_regimes_have_equal_single_object_marginals_and_nonzero_exceptions():
    states,priors,weights,names=hypotheses()
    assert len(priors)==8 and np.isclose(weights.sum(),1)
    for p in priors:
        assert np.isclose(p.sum(),1) and (p>0).all()
        assert np.allclose(marginalize(p,states,8),1/8)
    assert not np.allclose(priors[0],priors[-1])


def test_forecast_not_current_observation_and_hidden_regime_integrated():
    oracle=JointOracle(redraw=.2,exception=.15)
    forecast=oracle.observe([0,4],[[True,True,False,False],[False,False,True,True]],first=True)
    assert np.isclose(forecast.sum(),1) and (forecast>0).all()
    p=oracle.p.sum(0);states=oracle.states
    assert np.allclose(marginalize(p,states,8)[0],np.eye(8)[0])
    assert marginalize(forecast,states,8)[0,0]<1
    assert (oracle.p.sum(1)>0).all()  # no revelation of actual family


def test_cross_location_evidence_uses_only_inspected_locations():
    context={'nodes':[{'id':f'L{i}','type':'furniture'} for i in range(8)],'edges':[]}
    objects=[{'description':x,'category':'cup'} for x in ('A','B','C','D')]
    def event(t,l,which):
        return {'event_id':str(t),'time':t,'location':f'L{l}','exhaustive':True,'detection_probability':1.,
          'records':[dict(objects[i],relation='under') for i in which]}
    m=WindowEvidence(context,objects,[f'L{i}' for i in range(8)])
    es=[event(1,0,[0,1]),event(2,4,[2,3])];m.window(es)
    co=m.co_snapshot();assert len(co)==6*8*8
    assert sum(c['known'] for c in co)==6*4
    assert all(set(c['locations']) <= {'L0','L4'} for c in co if c['known'])
    assert all(c['counts']==[0,0,0,0] for c in co if not c['known'])
    before=copy.deepcopy(co);assert not m.window(es);assert m.co_snapshot()==before
    changed=copy.deepcopy(es);changed[0]['records']=[]
    with pytest.raises(ValueError):m.window(changed)


def test_pair_decoder_is_equivariant_to_simultaneous_object_location_swap():
    torch.manual_seed(4);h=WindowHead();z=torch.randn(12,48);b=torch.zeros(12,dtype=torch.long)
    ids=torch.tensor([[0,1],[2,3],[4,5],[6,7]])
    p=h(z,b,ids);q=h(z,b,ids[[1,0,3,2]])
    assert torch.allclose(p[:,[0,2,1,3,4,5]],q,atol=1e-6)


def test_four_object_eight_location_sampler_and_permutation():
    torch.manual_seed(2);model=LocationModel(dim=60,width=16,layers=1,heads=2)
    b={'memory':torch.randn(2,14,60),'mask':torch.ones(2,14,dtype=torch.bool),
       'objects':torch.tensor([[0,1,2,3]]*2),'candidates':torch.tensor([list(range(4,12))]*2),
       'y':torch.tensor([[0,1,6,7],[3,2,1,0]])}
    value=loss(model,b);value.backward();assert model.input.weight.grad.norm()>0
    model.eval();x=torch.tensor([[8,0,4,8],[2,8,8,7]]);t=torch.tensor([.3,.6])
    cond={k:b[k] for k in ('memory','mask','objects','candidates')}
    base=model(**cond,x=x,t=t);p=torch.randperm(8);inv=torch.argsort(p)
    cond['candidates']=cond['candidates'][:,p];xx=x.clone();xx[x<8]=inv[x[x<8]]
    assert torch.allclose(base,model(**cond,x=xx,t=t)[:,:,inv],atol=1e-5)
    draws=sample(model,b,8);assert draws.shape==(2,4) and draws.max()<8


def test_search_needs_joint_beyond_identical_marginals():
    states=configurations(4,2);p=np.zeros(16)
    p[1]=p[4]=p[11]=p[14]=.25 # paired supports (0,1) or (2,3)
    marginal=marginalize(p,states,4);independent=product_joint(marginal,states)
    assert np.allclose(marginal,.25)
    result=report_distribution(p,p,[0,1],states,4,[2])
    assert result['search']['2']['expected_success']==.5
    assert result['tv']==0
    assert np.abs(p-independent).sum()/2>.5


def test_joint_brier_sample_correction_removes_plugin_bias():
    # Enumerate all outcomes of two iid draws from Bernoulli(.5).
    values=[unbiased_sample_brier(counts,0) for counts in ([2,0],[1,1],[1,1],[0,2])]
    assert np.isclose(np.mean(values),.5)
    plugin=np.mean([sum((np.asarray(c)/2-np.array([1,0]))**2) for c in ([2,0],[1,1],[1,1],[0,2])])
    assert plugin>.5


def test_comparison_reports_reach_final_bootstrap_without_private_conditions(monkeypatch):
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    import run_joint_benchmark as runner
    model=LocationModel(dim=60,width=16,layers=1,heads=2)
    row={'z':torch.randn(16,48),'object_indices':[0,1,2,3],
         'candidate_indices':list(range(4,12)),'scene':10,'step':10,'family':'independent',
         'label':{'oracle_joint':[1/4096]*4096,'target_locations':[0,0,0,0]}}
    captured=[]
    def fake_sample(model,batch,steps):
        captured.append(set(batch))
        return torch.zeros_like(batch['objects'])
    monkeypatch.setattr(runner,'flow_sample',fake_sample)
    nep={'records':[{'scene':10,'step':10,'marginals':[[1/8]*8]*4}]}
    config={'evaluation_times':[10],'evaluation_samples':8,'sampling_steps':2,'search_budgets':[2,3,4]}
    report=runner.compare_predictions(model,[row],nep,config,torch.device('cpu'))
    assert captured==[{'memory','mask','objects','candidates'}]
    assert report['latent_dfm']['overall']['mean']['joint_brier_unbiased']==0
    assert report['latent_dfm']['records'][0]['search']['2']['success']==1
    intervals=runner.paired_bootstrap([report])
    assert intervals['accuracy_delta_higher_better']['mean']==0


