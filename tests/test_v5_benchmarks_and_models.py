"""CPU oracles and end-to-end checks for the V5 experimental workers."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))

import numpy as np
import pytest
import torch
from latentworld import voi_query_planner as legacy_voi
from latentworld.blind_routine_flow import CleanSelectiveForecaster, clean_pair_objective
from latentworld.complex_flow import sample_pairs_k
from latentworld.v5_models import V5SelectiveForecaster, build_deployment, reencode_belief
from latentworld.v5_benchmarks import (
    FAMILIES, SPLIT_SIZES, PublicHousehold, generate_household, history_markov_partition, partition_recovery,
    public_model_batch, public_pair_counts, shortcut_recovery_audit, split_household_id,
    support_shortcut_audit, support_spectral_partition, two_color_partition,
)
from latentworld import v5_batch_replay as vb
from latentworld import v5_factorized_search as fs
from latentworld.voi_query_planner import Belief


def _v5_model_fixture(q, k=3, t=4):
    g = torch.Generator().manual_seed(42)
    observed = torch.rand(1, q, k, t, generator=g) > .45
    found = observed & (torch.rand(1, q, k, t, generator=g) < .3)
    return dict(objects=torch.randn(1, q, 6, generator=g), furniture=torch.randn(1, k+2, 6, generator=g),
                support=torch.arange(q*k).reshape(1,q,k) % (k+2), query=torch.arange(q)[None],
                seq_events=torch.stack([observed,found], -1).float(), seq_valid=torch.ones(1,t,dtype=torch.bool))


def test_v5_reference_gate_arms_and_clean_parity():
    torch.manual_seed(92)
    q, k = 4, 3
    batch = _v5_model_fixture(q, k)
    old = CleanSelectiveForecaster(8, 4, k, 6)
    latent = old.encode(*(batch[key] for key in ("objects","furniture","seq_events","seq_valid","support")))
    ref = old.condition(latent,batch["query"])
    x = torch.tensor([[2,k*k]])
    t = torch.tensor([.4])
    base = None
    changes = []
    for direct,hop in ((True,True),(True,False),(False,True),(False,False)):
        net = V5SelectiveForecaster(8,4,k,6,direct_gate=direct,hop2_gate=hop)
        net.load_state_dict(old.state_dict(),strict=True)
        c = net.condition_public(batch)
        assert torch.equal(c[4],ref[4])
        if direct and hop:
            for a,b in zip(c,ref):
                assert torch.equal(a,b)
            assert torch.equal(net(c,x,t),old(ref,x,t))
            y=torch.tensor([[0,1,2,0]])
            torch.manual_seed(10)
            expected=clean_pair_objective(old,ref,y,"ar")
            torch.manual_seed(10)
            assert torch.equal(net.loss(c,y,"ar"),expected)
            expected=sample_pairs_k(old,ref,10,"flow",generator=torch.Generator().manual_seed(18))
            np.testing.assert_array_equal(net.sample(c,10,generator=torch.Generator().manual_seed(18)),expected)
            base=c[3]
        else:
            changes.append((base-c[3]).abs().max().item())
    assert min(changes)>0


@pytest.mark.parametrize("q", [1,3,4,5])
def test_v5_general_q_valid_slots_length_and_gradients(q):
    k=3
    batch=_v5_model_fixture(q,k)
    batch["valid_alt"]=torch.ones_like(batch["support"], dtype=torch.bool)
    batch["valid_alt"][0,0,1:]=False
    batch["support"][~batch["valid_alt"]]=-1
    model=V5SelectiveForecaster(8,4,k,6)
    for method in ("flow","ar"):
        c=model.condition_public(batch)
        loss=model.loss(c,torch.zeros(1,q,dtype=torch.long),method)
        assert torch.isfinite(loss)
        loss.backward()
        for p in model.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()
        model.zero_grad()
        samples=model.sample(c,27,method,generator=torch.Generator().manual_seed(24))
        assert samples.shape==(1,27,q)
        assert np.all(samples[:,:,0]==0)
        assert ((samples>=0)&(samples<k)).all()
        np.testing.assert_array_equal(samples,model.sample(c,27,method,generator=torch.Generator().manual_seed(24)))


def test_v5_m2_and_exact_reencode():
    rows=np.array([[0,0,1],[1,1,0],[1,1,1],[0,1,0]]*3)
    support=np.tile(np.arange(2),(3,1))
    b=legacy_voi.init_belief(rows,support,np.ones(support.shape,bool),2)
    groups=((0,1),(2,))
    m2=build_deployment("learned_clock_m2",b,partition=groups,clock_reference=[0,0,1])
    assert len(m2.components)==2
    np.testing.assert_allclose(m2.marginals(),b.marginals(),atol=1e-14,rtol=0)
    z,post=m2.condition([[1,.2],[.7,.5],[.1,.9]])
    assert 0<z<1 and not np.allclose(post.weights,m2.weights)
    model=V5SelectiveForecaster(8,4,3,6)
    batch=_v5_model_fixture(3)
    rng=torch.Generator().manual_seed(71)
    before=rng.get_state().clone()
    rec=reencode_belief(model,batch,groups,5,generator=rng)
    assert torch.equal(before,rng.get_state())
    states=np.array(list(__import__("itertools").product(range(5),repeat=3)))
    assert rec.probabilities(states).sum()==pytest.approx(1.)
    pair=model.condition_public(dict(batch,query=torch.tensor([[0,1]])))
    raw=pair[0][0,0,:,None]+pair[0][0,1,None,:]+.5*(pair[3][0,0,1]+pair[3][0,1,0].T)
    probs=raw.double().flatten().softmax(0).reshape(3,3).detach().numpy()
    marginal=rec.marginals()
    for j,w in enumerate((probs.sum(1),probs.sum(0))):
        np.testing.assert_allclose(marginal[j,batch["support"][0,j].numpy()],w,atol=2e-7)



def test_v5_design_ids_and_forced_clock_schedules():
    ids = [split_household_id(split, i, benchmark=b, shift=s, clock=c)
           for b in ('E1', 'E2') for s in ('fixed', 'random') for c in ('shared', 'local')
           for split, n in SPLIT_SIZES.items() for i in range(n)]
    assert min(ids) >= 9000000 and len(ids) == len(set(ids))
    fixture = generate_household('val', 4, smoke=True, seed=51)
    formal = generate_household('val', 4, smoke=False, seed=51)
    assert fixture.household_id >= 10000000 and formal.household_id < 10000000
    assert not np.array_equal(fixture.public.support,formal.public.support)
    f = generate_household('train', 1, shift='fixed', clock='local')
    r = generate_household('train', 1, shift='random', clock='local')
    s = generate_household('train', 1, shift='random', clock='shared')
    for x in (r, s):
        for field in ('support', 'queries', 'inspections', 'dist'):
            np.testing.assert_array_equal(getattr(f.public, field), getattr(x.public, field))
    force = f.evaluation.forced_by_block
    assert np.array_equal(np.flatnonzero(force[:, 0]) + 1, [10, 30, 60])
    assert (force == force[:, [0]]).all()
    assert (r.evaluation.forced_by_block.sum(0) == 3).all()
    assert not r.evaluation.forced_by_block[:4].any()
    assert np.unique(r.evaluation.forced_by_block, axis=1).shape[1] > 1
    assert np.unique(s.evaluation.redraw_by_block, axis=1).shape[1] == 1
    for t in [1, 9, 10, 11, 30, 60]:
        meta = f.evaluation.metadata_at(t)
        assert meta['is_forced_shift'] == (t in (10, 30, 60))
        assert meta['steps_since_shift'] == (None if t < 10 else 1 if t == 11 else 0)


def test_v5_e2_degree_geometry_labels_and_history_clock_order():
    for i, family in enumerate(FAMILIES):
        house = generate_household('train', i, benchmark='E2')
        pub, ev = house.public, house.evaluation
        assert (np.bincount(pub.support.ravel()) == 8).all()
        assert (np.diff(np.sort(pub.support, axis=1), axis=1) != 0).all()
        assert pub.support.shape == (48, 4)
        assert ev.family == family
        for t in [1, 17, 60]:
            query = pub.queries[t-1]
            sizes = sorted(map(len, ev.partition_at(t)))
            if family == 'linked':
                assert sizes in ([6, 6], [4, 4, 4])
            elif family == 'mixed':
                assert sizes == [1, 1, 1, 1, 1, 3, 4]
            else:
                assert sizes == [1] * 12
            before = ev.initial_slots if t == 1 else ev.target_slots[t-2]
            inspected = np.isin(pub.support, pub.inspections[t-1])
            np.testing.assert_array_equal(pub.history[t-1, ..., 0], inspected)
            np.testing.assert_array_equal(pub.history[t-1, ..., 1], inspected & (before[:, None] == np.arange(4)))
            assert ev.metadata_at(t)['actual_displaced_count'] == int((before[query] != ev.target_slots[t-1, query]).sum())
            assert np.array_equal(ev.target_sites[t-1], pub.support[np.arange(48), ev.target_slots[t-1]])
        audit = shortcut_recovery_audit(house, 60)
        assert audit['has_triangle'] and audit['coloring_abstained']
        support = pub.support[pub.queries[59]]
        assert len(audit['support_spectral_partition']) == 2
        assert audit['support_spectral_partition'] == support_spectral_partition(23 - support)
        assert audit['support_spectral_recovery'] == partition_recovery(audit['support_spectral_partition'], ev.partition_at(60))
        assert -1 <= audit['support_recovery']['ari'] <= 1
        assert audit['across_overlap_pairs'] > 0


def test_v5_public_model_features_and_sufficient_statistics_are_causal():
    h = generate_household('val', 1, benchmark='E2')
    t = 14
    p = h.public
    a = public_model_batch([(p, t)])
    cut = p.prefix(t)
    b = public_model_batch([(cut, t)])
    assert set(a) == {'objects', 'furniture', 'seq_events', 'seq_valid', 'support', 'query'}
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
    assert a['seq_events'].shape == (1, 12, 4, 60, 2)
    assert not a['seq_events'][:, :, :, t:].any() and int(a['seq_valid'].sum()) == t
    assert np.array_equal(a['support'][0], p.support[p.queries[t-1]])
    with pytest.raises(TypeError):
        public_model_batch([(h, t)])
    for u,v in zip(public_pair_counts(p,t),public_pair_counts(cut,t)):
        np.testing.assert_array_equal(u, v)
    pair, n_eff = public_pair_counts(p,60)
    assert np.allclose(pair, pair.transpose(1,0,3,2))
    assert np.allclose(n_eff,n_eff.T) and np.all(n_eff >= 0)
    assert two_color_partition([[0,1],[1,2],[0,2]]) is None
    assert two_color_partition([[0,2],[0,1],[1,3]]) == ((0,2),(1,))
    assert partition_recovery(((0,),(1,)), ((0,),(1,)))['ari'] == 1

def test_generator_informed_history_diagnostic_integrates_unknown_alignments_and_misses():
    t=24
    x=np.arange(t)%4
    values=np.column_stack([x,(x+2)%4,(np.arange(t)//4)%4])
    h=np.zeros((t,3,4,2),int)
    h[:,:,:,0]=1
    h[np.arange(t)[:,None],np.arange(3)[None,:],values,1]=1
    groups,p=history_markov_partition(h)
    assert groups==((0,1),(2,)) and p[0,1]>.99
    # A single paired sighting is equally probable under both hypotheses when
    # integrating the unknown correspondence over all 24 object-specific maps.
    assert history_markov_partition(h[:1])[1][0,1] == pytest.approx(.5)
    # Three negative inspections determine the fourth site even with no hits.
    equivalent=h.copy()
    equivalent[...,0]=1-h[...,1]
    equivalent[...,1]=0
    np.testing.assert_allclose(history_markov_partition(equivalent)[1],p)


def test_e4_coverage_projection_and_shared_detector():
    from v5_run_e4_homer import restricted, sensor_grid
    from latentworld.voi_query_planner import Belief
    base = Belief(np.array([[2, 0], [0, 1]]), np.array([.4, .6]), .8,
                  np.array([[.2, .1, .7],[.1, .5, .4]]), np.ones((2,3),bool), .2)
    sites = np.array([0, 2])
    covered = restricted(base, sites)
    worlds = np.array([[a,b] for a in range(2) for b in range(2)])
    from latentworld.v5_factorized_search import project_belief
    joint = project_belief(base, [(0,1)]).probabilities(sites[worlds])
    np.testing.assert_allclose(project_belief(covered,[(0,1)]).probabilities(worlds),
                               joint/joint.sum(), rtol=0., atol=5e-13)
    shared = sensor_grid("shared_open", sites, [2], 2)
    matched = sensor_grid("matched_independent", sites,[2], 2)
    np.testing.assert_array_equal(matched["det_prob"],
                                  np.broadcast_to(shared["det_prob"]*shared["p_open_vis"], (2,2)))
    assert shared["p_open_vis"].tolist()==[1., .85]


def test_e4_native_loho_source_boundary_and_shard_checkpoint(tmp_path, monkeypatch):
    import argparse
    import torch
    import v5_run_e4_homer as e4
    if not (e4.ROOT.parent/"datasets/HOMER_PLUS/common_data.json").is_file():
        pytest.skip("Native HOMER+ dataset is optional for this integration test")
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser()
    e4.configure(parser)
    args=parser.parse_args(["--held-out","HouseholdA","--fold-mode","loho"])
    args.smoke,args.device,args.seed,args.num_shards,args.shard_idx=True,"cpu",41,1,0
    args.output_dir,args.code_hash=tmp_path,"fixture"
    state={"locked":False}
    orig_day, orig_lock=e4.native_day,e4.locked_fold

    def isolated_day(root, house, part, day, layout, cache):
        if house=="HouseholdA":
            assert state["locked"] and part=="train" and day==60
        else:
            assert part=="train"
        return orig_day(root,house,part,day,layout,cache)

    def checked_lock(data, validation, *params):
        assert set(x[0] for x in data["training_provenance"])=={"HouseholdB","HouseholdC"}
        assert set(x[0] for x in validation)=={"HouseholdB","HouseholdC"}
        fitted=orig_lock(data,validation,*params)
        state["locked"]=True
        return fitted

    monkeypatch.setattr(e4,"native_day",isolated_day)
    monkeypatch.setattr(e4,"locked_fold",checked_lock)
    rows=list(e4.worker(args))
    used=[r for r in rows if r["eligible"]]
    assert {r["arm"] for r in used}==set(e4.ARMS)
    assert {r["sensor"] for r in used}==set(e4.SENSORS)
    assert {r["geometry"] for r in rows}==set(e4.GEOMETRIES)
    assert len({r["row_id"] for r in rows})==len(rows)
    assert all(r["protocol"]["fit_households"]==["HouseholdB","HouseholdC"] for r in used)
    assert all(r["max_marginal_error"] < 1e-12 for r in used)
    assert all(r["penalized_cost"] == r["total_cost"]+100*(not r["found_all"]) for r in used)
    def no_refit(*_args, **_kwargs):
        raise AssertionError("A second shard fit an identical fold twice")
    state["locked"]=False
    monkeypatch.setattr(e4,"train_srf",no_refit)
    assert list(e4.worker(args)) == rows
    summary=e4.report(rows)
    assert summary["episode_geometry_coverage"]["loho/topological_31"]["eligible"]==1
    assert all(cell["household_days"]==1 for cell in summary["metrics"].values())



def _replay_fixture():
    rng = np.random.default_rng(324)
    q,r=4,4
    x = rng.integers(r,size=(70,q))
    w=rng.dirichlet(np.ones(len(x)))
    p=rng.dirichlet(np.ones(r),size=q)
    base=Belief(x,w,.82,p,p>0,.18,p>0)
    partitions = [((0,1,2,3),),((0,1),(2,3)),((0,2),(1,),(3,)),tuple((j,) for j in range(q))]
    beliefs=[fs.project_belief(base,g) for g in partitions]
    poses=np.array([0.,1.3,3.7,5.9,1.])
    dist=np.abs(poses[:,None]-poses)
    return beliefs,x[:4],dist,np.linspace(.33,.97,q*r).reshape(q,r)


def _scalar_compact(belief,y,d,seed,det,env,h,cap,fail):
    q,r=belief.shape
    p=belief.marginals()
    unknown=np.ones(q,bool)
    visits=np.zeros(r,int)
    pos=r
    travel=0.
    trace=[]
    for t in range(h):
        routes=vb.compact_routes(p,d,pos,unknown,visits,h-t,cap,det,full_map=belief.full_map)
        if not routes.shape[1]:
            break
        costs=fs.route_expected_costs(belief,routes,pos,unknown,d,det,fail_penalty=fail)
        pick=int(np.flatnonzero(costs<=costs.min()+1e-10)[0])
        site=routes[pick,0]
        visits[site]+=1
        travel+=d[pos,site]
        pos=site
        hit=np.array([unknown[j] and site==y[j] and fs._inspection_coin(seed,int(site),int(visits[site]),j+1)<env[j,site]
                      for j in range(q)])
        z,post=belief.condition_visit_shared_occlusion(site,hit,1.,det,unfound=unknown)
        trace.append((site,visits[site],hit, z,len(routes)))
        # Independent public-reference update, calculated row by row.
        for j in np.flatnonzero(unknown):
            if hit[j]:
                p[j]=0
                p[j,site]=1
            else:
                p[j,site]*=1-det[j,site]
                if p[j].sum(): p[j]/=p[j].sum()
        unknown &= ~hit
        if post is None or not unknown.any():
            break
        belief=post
    return travel+len(trace)+fail*unknown.any(),trace


def test_batched_route_values_match_stage1_before_and_after_evidence():
    beliefs,y,d,det=_replay_fixture()
    b,q,r=len(beliefs),*beliefs[0].shape
    packed=vb._PackedBeliefs(beliefs,'cpu')
    grids=torch.as_tensor(np.repeat(det[None],b,axis=0))
    ds=torch.as_tensor(np.repeat(d[None],b,axis=0))
    active=np.ones((b,q),bool)
    active[1,1]=False
    active[2,2:]=False
    routes=torch.tensor([[[0,2,2,3],[3,2,1,3],[1,0,1,2]]]*b)
    pos=torch.tensor([r,1,2,3])
    rng=np.random.default_rng(390)
    evidence=rng.uniform(.1,1.,(b,q,r))
    for turn in range(2):
        costs=packed.costs(routes,pos,torch.tensor(active),ds,grids,39.).numpy()
        for i in range(b):
            expected=fs.route_expected_costs(beliefs[i],routes[i].numpy(),int(pos[i]),active[i],d,det,fail_penalty=39.)
            np.testing.assert_allclose(costs[i],expected,atol=1e-11,rtol=0)
        if turn==0:
            z=packed.condition(torch.tensor(evidence)).numpy()
            for i in range(b):
                target,beliefs[i]=beliefs[i].condition(evidence[i])
                assert z[i]==pytest.approx(target,rel=0,abs=1e-13)


def test_compact_batch_actions_sensor_coins_costs_and_caps_match_scalar_reference():
    beliefs,y,d,det=_replay_fixture()
    env=np.full_like(det,.79)
    seeds=[63,92,27,22]
    for cap,h in [(2,8),(1,4),(2,3),(2,0)]:
        out=vb.replay_batch(beliefs,y,d,seeds,device='cpu',det_prob=det,d_env=env,
                           max_revisits=cap,H_max=h,fail_penalty=39.)
        for i,(prior,result) in enumerate(zip(beliefs,out)):
            expected,trace=_scalar_compact(prior,y[i],d,seeds[i],det,env,h,cap,39.)
            assert result['penalized_cost']==pytest.approx(expected)
            assert len(trace)==result['visits']==len(result['trace'])
            for (site,ordinal,hit,z,nroutes),actual in zip(trace,result['trace']):
                assert site==actual['site'] and ordinal==actual['visit_number']<=cap
                assert list(hit)==actual['detected']
                assert actual['observation_probability']==pytest.approx(z,rel=0,abs=3e-12)
                assert actual['library_size']==nroutes
    p=beliefs[0].marginals()
    routes=vb.compact_routes(p,d,0,np.ones(4,bool),np.ones(4,int),8,1,1.)
    assert routes.shape==(1,0)
    assert vb.replay_batch([],[],[],[],device='cpu')==[]


def test_impossible_observation_and_partial_legal_support():
    far=fs.FactorizedBelief([fs.FactorBlock.categorical(0,[1.,0.,0.])])
    broad=fs.FactorizedBelief([fs.FactorBlock.categorical(0,[.5,.5,0.])])
    d=np.ones((4,4))-np.eye(4)
    result=vb.replay_batch([far,broad],[[2],[1]],d,[1,5],device='cpu',det_prob=1.,max_revisits=1)
    assert result[0]['termination']=='zero_model_evidence' and result[0]['penalized_cost']==102.
    assert result[1]['found_all']


def test_shared_environment_coins_and_trace_free_replay():
    q,r=2,1
    b=fs.FactorizedBelief([fs.FactorBlock.categorical(i,[1.]) for i in range(q)])
    seeds=list(range(12))
    data=([b]*len(seeds),np.zeros((len(seeds),q),int),np.zeros((r+1,r+1)),seeds)
    kw=dict(device='cpu',det_prob=.5,d_env=1.,p_open_env=.5,H_max=1)
    with_trace=vb.replay_batch(*data,**kw)
    compact=vb.replay_batch(*data,**kw,return_trace=False)
    for seed,row,small in zip(seeds,with_trace,compact):
        expected=fs._inspection_coin(seed,0,1,0)<.5
        assert row['trace'][0]['detected']==[expected,expected]
        assert small=={k:v for k,v in row.items() if k!='trace'}


def test_two_visit_event_contraction_matches_dense_prefixes_with_variable_lengths():
    rng=np.random.default_rng(827)
    q,r=4,12
    x=rng.integers(r,size=(173,q))
    w=rng.dirichlet(np.ones(len(x)))
    p=rng.dirichlet(np.ones(r),size=q)
    base=Belief(x,w,.9,p,p>0,.1,p>0)
    beliefs=[fs.project_belief(base,part) for part in [((0,1,2,3),),((0,1),(2,3))]]
    packed=vb._PackedBeliefs(beliefs,'cpu')
    h = 2*r
    active=torch.tensor([[1,1,1,0],[0,0,1,1]],dtype=torch.bool)
    det=torch.tensor(rng.uniform(.21,1.,size=(2,q,r)))
    panel=np.stack([np.tile(np.arange(r),2),np.repeat(np.arange(r),2),
                   rng.permutation(np.repeat(np.arange(r),2))])
    batch=torch.tensor(np.stack([panel,panel]))
    # Padding after the admissible budget is represented by index R.
    batch[1,:,13:]=r
    dist=torch.tensor(rng.uniform(0.,3.,size=(2,r+1,r+1)))
    args=(batch,torch.tensor([2,1]),active,dist,det,100.)
    np.testing.assert_allclose(packed.costs(*args,two_visits=True),packed.costs(*args),
                               atol=2e-12,rtol=0.)
    for i,belief in enumerate(beliefs):
        z=[]
        for route in batch[i].numpy():
            z.extend(fs.route_expected_costs(belief,route[route<r][None],int(args[1][i]),active[i].numpy(),
                                           dist[i].numpy(),det[i].numpy(),fail_penalty=100.))
        np.testing.assert_allclose(packed.costs(*args,two_visits=True)[i],z,atol=2e-12,rtol=0.)


def test_fast_selector_matches_stage1_full_panel():
    from latentworld.v5_factorized_search import _decision_candidates, _decision_panel, _panel_losses
    from v5_synthetic import panel_for, selector_table
    rng = np.random.default_rng(871)
    q, k = 4, 3
    sup = np.tile(np.arange(k),(q,1))
    b = legacy_voi.init_belief(rng.integers(k, size=(37,q)), sup, sup>=0, k)
    gates = rng.random((q,q))
    gates = (gates+gates.T)/2
    ex = panel_for(b,np.ones((k+1,k+1))-np.eye(k+1),gates,np.full_like(gates,3.),None,0)
    target = legacy_voi.condition(b,rng.uniform(.1,1.,(q,k)))[1]
    actual,features,loss = selector_table(ex,val_target=target)
    ref,expected,predicted = _decision_candidates(ex,None,2.)
    assert tuple(actual)==ref
    np.testing.assert_allclose(features,expected,rtol=0.,atol=1e-12)
    truth = _decision_panel(ex,target)
    target_loss = [sum(_panel_losses(p,truth)) + truth[0][p[0].argmin()]-truth[0].min()
                   for p in predicted]
    np.testing.assert_allclose(loss,target_loss,rtol=0.,atol=1e-12)


@pytest.mark.parametrize('name,options', [
    ('e1_e3', []), ('e2_q12', []),
    ('e4_homer', ['--fold-mode','loho','--held-out','HouseholdA']),
    ('e5_timing', []),
])
def test_experiment_cli_worker_and_aggregate(tmp_path, name, options):
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[1]
    if name=='e4_homer' and not (root.parent/'datasets/HOMER_PLUS/common_data.json').is_file():
        pytest.skip('External native HOMER+ corpus is required for native replay')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', PYTHONPATH=os.pathsep.join(str(root/p) for p in
               ('src','scripts','.deps/discrete_flow')))
    cli = [sys.executable,str(root/f'scripts/v5_run_{name}.py'),'--smoke',
           '--output-dir',str(tmp_path),'--seed','41',*options]
    subprocess.run(cli,env=env,check=True,capture_output=True,text=True)
    subprocess.run([*cli,'--aggregate'],env=env,check=True,capture_output=True,text=True)
    summary = json.loads((tmp_path/'summary-seed41.json').read_text())
    rows = [json.loads(line) for line in (tmp_path/'rows-seed41.jsonl').read_text().splitlines()]
    assert summary['rows']==len(rows)>0
    if name in ('e1_e3','e2_q12'):
        assert all(row['household_id']>=10_000_000 for row in rows if 'household_id' in row)
        if name=='e1_e3':
            assert {r['arm'] for r in rows if r['experiment']=='E3'} >= {'D0H0','D1H0','D0H1','D1H1','no_hop2'}
            assert {r['scenario'] for r in rows if 'scenario' in r} >= {'low','perfect','mismatch','shared','ask_1','ask_6'}
        else:
            assert len({r['draw_count'] for r in rows if 'draw_count' in r})==4
            assert 'geometry_audit' in summary['report']
            raw=(tmp_path/'rows-seed41.jsonl').read_bytes()
            split=[*cli,'--num-shards','2']
            subprocess.run([*split,'--shard-idx','1'],env=env,check=True,capture_output=True)
            incomplete=subprocess.run([*split,'--aggregate'],env=env,capture_output=True,text=True)
            assert incomplete.returncode!=0 and 'Missing 1 required shards' in incomplete.stderr
            subprocess.run([*split,'--shard-idx','0'],env=env,check=True,capture_output=True)
            subprocess.run([*split,'--aggregate'],env=env,check=True,capture_output=True)
            assert (tmp_path/'rows-seed41.jsonl').read_bytes()==raw


def test_gate_and_coupling_score_families_and_legal_draw_projection():
    from latentworld.v5_models import belief_from_draws, structure_scores
    batch = _v5_model_fixture(3)
    model = V5SelectiveForecaster(8,4,3,6)
    cond = model.condition_public(batch)
    assert torch.equal(structure_scores(cond),cond[4])
    scores = structure_scores(cond,'|W|')
    assert torch.equal(scores,scores.transpose(1,2))
    assert torch.all((0<=scores) & (scores<=1))
    draws = model.sample(cond,12)[0]
    support = batch['support'][0].numpy()
    base = belief_from_draws(draws,support,5)
    product = build_deployment('analytic_product',base)
    np.testing.assert_allclose(product.marginals(),base.marginals(),rtol=0.,atol=1e-13)
