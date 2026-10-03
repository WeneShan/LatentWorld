"""Causal contracts for hard routing and the exact old Direct path."""
import copy
from dataclasses import replace
import random
import time

import pytest
import torch

from test_flow import TinyText, sample
from test_real_direct import two_scene_data
from latentworld.common import ROOT, read_json
from latentworld.hardroute_delta_model import build_hard_delta_model
from latentworld.hardroute_model import HardRouteTeacher
from latentworld.real_direct_data import real_query
from latentworld.real_direct_model import RealDirectTeacher
from latentworld.reference_data import ReferenceCorpus, collate
from latentworld.reference_metrics import evaluate, equivariance
from latentworld.reference_model import listwise_loss
from latentworld.v3_metrics import fit_prior


@pytest.fixture
def hardcfg():
    torch.set_num_threads(1)
    cfg = read_json(ROOT/'configs/hardroute_delta.json')
    cfg.update(semantic_dim=32, tiny_queries=4, tiny_updates=2, validation_every=2,
               checkpoint_every=1)
    cfg['direct_config'].update(dimension=32, reader_hidden=32, slots=2, reader_depth=1,
                                bottleneck_depth=1, time_features=8)
    return cfg


def test_hard_routing_preserves_observed_old_path_and_handles_prior_ties(hardcfg,sample):
    public,_=sample
    core=hardcfg['direct_config']
    original=RealDirectTeacher(core,TinyText()).eval()
    routed=HardRouteTeacher(core,TinyText(),{'cup':{'table':4,'cabinet':4}}).eval()
    routed.load_state_dict(original.state_dict())
    events=[s['observation'] for s in public['steps'][:2]]
    q=real_query(public,2)
    a=original(public['context'],events,2)
    b=routed(public['context'],events,2)
    torch.testing.assert_close(a,b,atol=0,rtol=0)
    torch.testing.assert_close(original.reader(a,q),routed.reader(b,q),atol=0,rtol=0)
    routed(public['context'],[],0)
    scores=routed.reader(b,q)
    assert scores[0,0]==scores[0,1]
    assert routed.reader.last_route=='prior'


@pytest.mark.parametrize('family',['d1','d2','d3','d4'])
def test_actual_modules_observed_gradient_padding_permutation(hardcfg,sample,family):
    public,_=sample
    events=[s['observation'] for s in public['steps'][:2]]
    model=build_hard_delta_model(hardcfg,family+'_tiny',TinyText(),{}).eval()
    q=real_query(public,2)
    memory=model(public['context'],events,2)
    logits=model.reader(memory,q)
    flipped=model.reader(memory,replace(q,candidates=q.candidates[::-1]))
    torch.testing.assert_close(logits,flipped.flip(-1),atol=1e-5,rtol=1e-5)
    positive=torch.tensor([[False,True]])
    listwise_loss(logits,positive,torch.ones_like(positive)).backward()
    assert model.adapter.project[0].weight.grad.abs().sum()>0
    assert all(p.grad is None for p in model.bottleneck.parameters())
    zero=model.reader(torch.zeros_like(memory),q)
    torch.testing.assert_close(zero,zero[:,:1].expand_as(zero),atol=1e-6,rtol=1e-6)


def test_exact_old_final_readout_is_retained(hardcfg,sample):
    public,_=sample
    old=HardRouteTeacher(hardcfg['direct_config'],TinyText(),{}).eval()
    d4=build_hard_delta_model(hardcfg,'d4_tiny',TinyText(),{}).eval()
    result=d4.load_state_dict(old.state_dict(),strict=False)
    assert result.missing_keys==['reader.pointer_scale'] and not result.unexpected_keys
    events=[s['observation'] for s in public['steps'][:2]]
    q=real_query(public,2)
    a=old(public['context'],events,2); b=d4(public['context'],events,2)
    torch.testing.assert_close(old.reader(a,q),d4.reader(b,q),atol=0,rtol=0)


def test_route_uses_actual_prefix_and_not_source_label(hardcfg,tmp_path,sample):
    data=two_scene_data(tmp_path/'data',sample)
    corpus=ReferenceCorpus(data[0],fit_prior(data[0]),hardcfg,'p4_layout',TinyText())
    assert not corpus.item(0)[0]['route_seen']
    assert corpus.item(2)[0]['route_seen']
    corpus.examples[2]['rule']['source']='category_prior'  # metadata cannot choose route
    assert corpus.item(2)[0]['route_seen']
    for f in corpus.scenes[1]['facts']:
        f['description']='different_public_object'
    assert not corpus.item(2,intervention='other_scene')[0]['route_seen']


def test_direct_rename_keeps_candidate_coordinate_consistent(hardcfg,tmp_path,sample):
    data=two_scene_data(tmp_path/'data',sample)
    corpus=ReferenceCorpus(data[0],fit_prior(data[0]),hardcfg,'p4_direct',TinyText())
    model=HardRouteTeacher(hardcfg['direct_config'],TinyText(),fit_prior(data[0])).eval()
    rows=evaluate(model,corpus,[0],seed=1)
    renamed=evaluate(model,corpus,[0],rename=True,permutation=True,seed=1)
    assert rows[0]['rule_agreement'] and renamed[0]['rule_agreement']
    assert set(renamed[0]['positives']) <= set(renamed[0]['candidates'])
