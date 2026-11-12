import copy
import importlib.util
from pathlib import Path
import pytest
import torch
from latentworld.node_graph_memory import *
from latentworld.node_graph_evaluation import evaluate,gate

torch.set_num_threads(1)
R=['contains']; T=[('furniture','object','contains')]

def fixture_graph():
    nodes=[]
    for key,kind in [('a','furniture'),('b','furniture'),('object::cup::cup','object'),('object::book::book','object')]:
        description=key.split('::')[-1]
        nodes.append(dict(key=key,type=kind,description=description,category=description,from_observation=True,time_since_observed=3,times_observed=17,time_since_state_change=-1,times_state_changed=0))
    edges=[dict(source='a',target='object::cup::cup',relation='contains',prob=.2,time_since_observed=3,times_observed=27),dict(source='b',target='object::book::book',relation='contains',prob=.2,time_since_observed=8,times_observed=41)]
    return {'nodes':nodes,'edges':edges}


def tiny():
    return NodeGraphTeacher(R,T,latent_dim=8,width=16,depth=2)


def test_loss_connects_all_positive_bindings_and_attributes():
    model=tiny(); b=GraphBatch(fixture_graph(),R,T)
    loss,state=reconstruction_loss(model,b); loss.backward()
    assert state.z.shape==(4,8)
    assert b.labels.sum()==2 and b.legal.sum()==4
    assert torch.isfinite(loss)
    assert model.output.weight.grad.abs().sum()>0
    assert model.decoder.edge_head[-1].weight.grad.abs().sum()>0


def test_registry_rejects_hidden_state():
    with pytest.raises(ValueError): GraphLatentState([{'key':'a','edges':[]}],torch.zeros(1,8))
    with pytest.raises(ValueError): GraphLatentState([{'key':'a'},{'key':'a'}],torch.zeros(2,8))


def test_field_roundtrip_preserves_large_counts_and_sentinel():
    x=torch.tensor([-1.,0.,1.,10.,100.,4000.])
    assert torch.allclose(inverse(transform(x,'times_observed'),'times_observed'),x,atol=.003)
    raw,encoded,valid=attributes([{'prob':None},{'prob':0.}],['prob'],'cpu')
    assert valid[:,0].tolist()==[False,True]


def test_decoder_equivariant_and_target_isolation():
    m=tiny().eval(); b=GraphBatch(fixture_graph(),R,T); s=m.encode_graph(b)
    logits=m.decoder.decode_graph(s)[0]
    p=torch.tensor([3,1,0,2]); inv=p.argsort()
    ps=GraphLatentState([s.registry[i] for i in p],s.z[p])
    assert torch.allclose(logits,m.decoder.decode_graph(ps)[0][inv][:,inv],atol=1e-5)
    b.labels.fill_(0); b.node_attr.fill_(999); b.edge_attr.fill_(999)
    assert torch.equal(logits,m.decoder.decode_graph(s)[0])


def test_direction_and_multi_relation_preserved():
    g=fixture_graph();g['edges'].append(dict(g['edges'][0],relation='under'))
    b=GraphBatch(g,['contains','under'],T+[('furniture','object','under')])
    i,j=b.edge_index[0];assert b.labels[i,j].sum()==2 and b.labels[j,i].sum()==0


def test_prefix_registry_merges_by_sgm_description():
    registry=[dict(key='a',type='furniture',category='table',description='table')]
    obs={'location':'a','records':[{'description':'cup','category':'cup','relation':'contains'}]}
    first=extend_registry(registry,obs)
    assert len(first)==2
    obs['records'][0]['category']='new_category'
    assert extend_registry(first,obs)==first
    assert all(set(r)<=set(PUBLIC) for r in first)


def test_flow_birth_alignment_and_empty_observation():
    flow=NodeGraphFlow(R,8,16,2,4)
    registry=[dict(key='a',type='furniture',category='table',description='table')]
    s=GraphLatentState(registry,torch.ones(1,8))
    obs={'location':'a','records':[{'description':'cup','category':'cup','relation':'contains'}]}
    cond=flow.condition(s,obs,1)
    assert len(cond[0])==2 and cond[3].sum()==1 and len(cond[4])==2
    assert torch.equal(cond[1][0],s.z[0]) and cond[1][1].sum()==0
    empty=flow.condition(s,{'location':'a','records':[]},1)
    assert len(empty[4])==1
    loss,clean,t=flow.flow_loss(torch.randn(2,8),cond,tau=.5);loss.backward()
    assert flow.out.weight.grad.abs().sum()>0 and clean.shape==(2,8)


def test_heun_constant_velocity_and_no_self_conditioning():
    flow=NodeGraphFlow(R,8,16,2,4)
    s=GraphLatentState([dict(key='a',type='furniture',description='a',category='a')],torch.zeros(1,8))
    cond=flow.condition(s,{'location':'a','records':[]})
    flow.velocity=lambda x,t,c:torch.ones_like(x)*3
    result=flow.sample(cond,16,noise=torch.zeros_like(s.z))
    assert torch.allclose(result.z,torch.ones_like(s.z)*3)
    with pytest.raises(ValueError): flow.sample(cond,0)


def test_input_record_order_invariance():
    m=tiny().eval();g=fixture_graph();b=GraphBatch(g,R,T);z=m.encode_graph(b).z
    g['nodes'].reverse();g['edges'].reverse()
    assert torch.allclose(m.encode_graph(GraphBatch(g,R,T)).z,z,atol=1e-5)


def test_constant_history_does_not_pass_gate():
    normal={'static':{'precision':1.,'recall':1.,'f1':1.},'dynamic':{'precision':1.,'recall':1.,'f1':1.},'attributes':{'edge.times_state_changed':{'constant':True,'validity_accuracy':1}}}
    report=dict(normal=normal,zero={'dynamic':{'f1':0}},paired_both=1.,permutation_max_error=0.,rename_f1_drop=0.)
    result=gate(report)
    assert not result['passed'] and not result['checks']['count_support']


def pipeline():
    p=Path(__file__).parents[1]/'scripts/train_node_graph_pipeline.py'
    spec=importlib.util.spec_from_file_location('node_pipeline',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def test_flow_requires_exact_teacher_gate(tmp_path):
    m=pipeline();p=tmp_path/'teacher.pt';p.write_bytes(b'teacher')
    g={'schema':SCHEMA,'passed':True,'flow_authorized':True,'teacher_sha256':m.sha(p),'fingerprint':'abc'}
    m.authorize(g,p,'abc')
    for bad in ({**g,'passed':False},{**g,'teacher_sha256':'bad'},{**g,'schema':'old'}):
        with pytest.raises(ValueError):m.authorize(bad,p,'abc')


def test_binding_swap_really_changes_required_edges():
    from latentworld.sgm_graph_snapshot_v21 import make_swap
    m=tiny();g=fixture_graph();a=GraphBatch(g,R,T)
    sw=make_swap({'graph':g},seed=41);b=GraphBatch(sw['graph'],R,T)
    assert sw['augmentation']['eligible_for_flow_target'] is False
    assert (a.labels!=b.labels).sum()==4
    l=binding_loss(m,a,b);l.backward();assert torch.isfinite(l)


def test_initial_public_layout_has_no_dynamic_state():
    context={'nodes':[{'id':'a','type':'furniture','category':'table','description':'table'}],'edges':[]}
    graph=initial_graph(context)
    assert graph['nodes'][0]['times_observed']==0
    assert graph['nodes'][0]['time_since_observed']==-1
    assert not graph['edges']


def test_encoder_receives_no_stale_target_cache():
    m=tiny();g=fixture_graph();a=GraphBatch(g,R,T)
    changed=copy.deepcopy(g);changed['nodes'][0]['times_observed']=999
    b=GraphBatch(changed,R,T)
    assert not torch.allclose(m.encode_graph(a).z,m.encode_graph(b).z)


def test_frozen_decoder_allows_flow_gradients_without_teacher_update():
    m=tiny().requires_grad_(False); b=GraphBatch(fixture_graph(),R,T)
    z=torch.randn(4,8,requires_grad=True)
    l,_=reconstruction_loss(m,b,GraphLatentState(b.registry,z));l.backward()
    assert z.grad is not None and z.grad.abs().sum()>0
    assert all(p.grad is None for p in m.parameters())
