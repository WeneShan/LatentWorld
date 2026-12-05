"""Exact-energy, compositional-belief and replay-contract regressions for B2 Part A."""
import gzip
from itertools import product as product_worlds
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))


from latentworld.b2_composite_replay import BlockProduct, common_site_audit, no_ask_replay
from latentworld.voi_query_planner import Belief, condition, independent_belief, init_belief, make_routes


def test_public_partner_and_hidden_order():
    from b2_mrf_forecasts import compose_queries
    from latentworld.complex_routines import complex_search_tasks
    from run_b2_blind_voi_confirmatory import configuration
    cfg = configuration(False)
    groups, tasks = complex_search_tasks(cfg, 8000000, 60)
    for step in (9, 10, 29, 30, 59, 60):
        a = tasks[step-1]
        panels = compose_queries(cfg, 8000000, step, a)
        reordered = compose_queries(cfg, 8000000, step, a[::-1])
        np.testing.assert_array_equal(panels['a'], a)
        np.testing.assert_array_equal(reordered['b'], panels['b'])
        np.testing.assert_array_equal(reordered['q12'], panels['q12'])
        assert any(set(g) == set(panels['b']) for g in groups)
        assert not set(a) & set(panels['b'])
        assert set(panels['q12']) == set(a) | set(panels['b'])


def test_cpu_smoke_parallel_resume(tmp_path):
    from latentworld.common import digest, read_json
    run = tmp_path/'part_a'
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': ''}
    script = ROOT/'scripts/run_b2_mrf_and_q12.py'
    def launch(workers):
        result = subprocess.run([sys.executable, str(script), '--run', str(run),
                                 '--cpu-smoke', '--eval-workers', str(workers)],
                                cwd=ROOT, env=env, timeout=180, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
    launch(1)
    names = ['report.md', 'summary.json', 'scaling.json', 'protocol.json', 'episodes.jsonl.gz']
    outputs = [run/('b2_mrf_q12_'+name) for name in names]
    originals = [p.read_bytes() for p in outputs]
    protocol = read_json(outputs[3])
    assert protocol['paired_records'] == 6
    assert protocol['test_family_counts'] == dict(linked=1, mixed=1, independent=1)
    measurements = read_json(outputs[2])['profile']['records']
    assert [(r['q'], r['states']) for r in measurements] == [(q,4**q) for q in range(4,13,2)]
    assert all(r['flow_1024_end_to_end']['median_ms'] > 0 for r in measurements)
    with gzip.open(outputs[4], 'rt') as f:
        episodes = [json.loads(line) for line in f]
    assert len({(r['house'],r['step'],r['seed']) for r in episodes}) == 6
    for row in episodes:
        assert set(row['panels']) == {'a','b','q12'}
        a, b, q12 = (row['panels'][k] for k in ('a','b','q12'))
        assert set(q12['query']) == set(a['query']) | set(b['query'])
        assert set(a['methods']) - set(b['methods']) == {'exact_mrf_ungated','exact_mrf_selective'}
        assert set(q12['methods']) - set(b['methods']) == {'block_product'}
        assert set(q12['edges']['strengths']) == set(q12['methods'])
        assert not np.any(q12['edges']['strengths']['blind_bayesian'])
        assert all(a['methods'][m]['exact']['joint_nll'] > 0 for m in ('exact_mrf_ungated','exact_mrf_selective'))
    shards = sorted((run/'shards').rglob('*.json.gz'))
    assert len(shards) == 3
    untouched_mtime = shards[-1].stat().st_mtime_ns
    selected = read_json(shards[0])
    assert selected['checksum'] == digest(selected['records'])
    weights = {p:p.stat().st_mtime_ns for p in (run/'checkpoints').rglob('last.pt')}
    assert len(weights) == 2
    for path in shards[:2]:
        path.unlink()
    launch(2)
    assert read_json(shards[0]) == selected
    assert shards[-1].stat().st_mtime_ns == untouched_mtime
    assert all(p.stat().st_mtime_ns == t for p,t in weights.items())
    assert [p.read_bytes() for p in outputs] == originals


def test_q6_design_and_exact_logz_gradient_against_enumeration():
    import itertools
    import pytest
    import torch
    from latentworld.b2_exact_mrf_and_q12 import MRFPotentials, design_matrix, exact_logits, state_ids

    design = design_matrix(6, 4)
    assert design.shape == (4096,264)
    assert torch.equal(design.sum(1), torch.full((4096,),21.))
    q, k = 3, 2
    gen = torch.Generator().manual_seed(19)
    u = torch.randn(2,q,k,dtype=torch.double,generator=gen).requires_grad_()
    edge = torch.randn(2,q,q,k,k,dtype=torch.double,generator=gen).requires_grad_()
    pot = MRFPotentials(u,edge,torch.ones(2,q,q))
    logits = exact_logits(pot, design_matrix(q,k,dtype=torch.double))
    truth = torch.tensor([[1,0,0],[0,1,1]])
    values = []
    for reversed_slots in itertools.product(range(k), repeat=q):
        x = reversed_slots[::-1]
        value = sum(u[:,j,x[j]] for j in range(q))
        value = value + sum(edge[:,i,j,x[i],x[j]] for i in range(q) for j in range(i+1,q))
        values.append(value)
    brute = torch.stack(values, dim=1)
    torch.testing.assert_close(logits, brute)
    f = torch.nn.functional.cross_entropy
    gradient = torch.autograd.grad(f(logits,state_ids(truth,k)),(u,edge))
    reference = torch.autograd.grad(f(brute,state_ids(truth,k)),(u,edge))
    for a,b in zip(gradient,reference):
        torch.testing.assert_close(a,b,rtol=1e-10,atol=1e-12)
    with pytest.raises(ValueError,match='Dense'):
        design_matrix(12,4)


def test_mrf_shared_initialization_gate_once_and_q12_equivariance():
    import torch
    from latentworld.b2_exact_mrf_and_q12 import ExactPairwiseMRF, gauge_pair
    from latentworld.blind_routine_flow import CleanSelectiveForecaster

    q,k = 12,4
    def make(cls, **kwargs):
        torch.manual_seed(73)
        return cls(8,3,k=k,**kwargs).eval()
    selective = make(ExactPairwiseMRF, selective=True)
    ungated = make(ExactPairwiseMRF, selective=False)
    clean = make(CleanSelectiveForecaster)
    for key,weight in ungated.named_parameters():
        torch.testing.assert_close(weight,dict(selective.named_parameters())[key],rtol=0,atol=0)
    obj, site = torch.randn(1,q,48),torch.randn(1,24,48)
    support = torch.stack([torch.randperm(24)[:k] for _ in range(q)])[None]
    events = torch.rand(1,q,k,3,2).round()
    events[...,1] *= events[...,0]
    valid = torch.ones(1,3,dtype=torch.bool)
    query = torch.arange(q)[None]
    order = torch.randperm(q)
    renames = torch.stack([torch.randperm(k) for _ in range(q)])
    renamed_events = events[:, torch.arange(q)[:,None], renames]
    renamed_support = support[:, torch.arange(q)[:,None], renames]
    for model in (selective,ungated):
        p = model.condition(model.encode(obj,site,events,valid,support),query)
        z = model.condition(model.encode(obj,site,renamed_events,valid,renamed_support),query[:,order])
        assert p.pair.shape == (1,q,q,k,k)
        torch.testing.assert_close(p.pair,p.pair.transpose(1,2).transpose(3,4))
        assert torch.all(p.pair[:,torch.arange(q),torch.arange(q)] == 0)
        torch.testing.assert_close(p.pair.mean(-1),torch.zeros(1,q,q,k),rtol=0,atol=1e-6)
        torch.testing.assert_close(p.pair.mean(-2),torch.zeros(1,q,q,k),rtol=0,atol=1e-6)
        expected_u = p.unary[0,order[:,None],renames[order]]
        torch.testing.assert_close(z.unary[0],expected_u,rtol=1e-5,atol=1e-6)
        for a,i in enumerate(order):
            for b,j in enumerate(order):
                torch.testing.assert_close(z.pair[0,a,b], p.pair[0,i,j][renames[i]][:,renames[j]],
                                           rtol=1e-5,atol=1e-6)
        if model.selective:
            original = clean.condition(clean.encode(obj,site,events,valid,support),query)
            torch.testing.assert_close(p.pair,gauge_pair(original[3]))
            torch.testing.assert_close(p.gate,original[4])
        else:
            torch.testing.assert_close(p.gate[0],1-torch.eye(q))
            zero = ungated.condition(ungated.encode(obj,site,events*0,valid,support),query)
            assert torch.count_nonzero(zero.pair) == 0


def test_mrf_streaming_chunk_boundaries_and_exact_sampler():
    import torch
    from latentworld.b2_exact_mrf_and_q12 import (MRFPotentials, StreamingEnumeration, design_matrix,
                                                 exact_logits, state_ids)
    gen = torch.Generator().manual_seed(8)
    u = torch.randn(1,3,2,dtype=torch.double,generator=gen)
    edges = torch.randn(1,3,3,2,2,dtype=torch.double,generator=gen)
    pot = MRFPotentials(u,edges,torch.ones(1,3,3))
    logits = exact_logits(pot,design_matrix(3,2,dtype=torch.double))[0]
    stream = StreamingEnumeration(pot,chunk_size=3)
    torch.testing.assert_close(stream.log_z(),logits.logsumexp(0))
    torch.testing.assert_close(torch.cat([stream.scores(i) for i in (0,3,6)]),logits)
    draws = stream.sample(5000,generator=gen)
    freq = torch.bincount(state_ids(draws,2),minlength=8)/len(draws)
    torch.testing.assert_close(freq.double(),logits.softmax(0),rtol=0,atol=.025)
    q12 = StreamingEnumeration(MRFPotentials(torch.zeros(1,12,4),torch.ones(1,12,12,4,4),
                                             torch.ones(1,12,12)),chunk_size=2)
    assert q12.count == 16777216
    assert q12.scores(q12.count-1).tolist() == [66.]


def test_exact_mrf_resume_and_smoothing_replay(tmp_path, monkeypatch):
    import torch
    import pytest
    import b2_mrf_training as training
    from run_b2_blind_voi_confirmatory import configuration
    from latentworld.b2_blind_interactive import prepare_split

    cfg = configuration(True)
    cfg.update(batch_size=1, updates=2, validate_every=1)
    cache = tmp_path/'nodes'
    files = {s:prepare_split(tmp_path/'data',cache,s,1,cfg['offsets'][s],cfg) for s in ('train','val')}
    refs = [(files['val'][0],1)]
    def run(dest):
        return training.train_mrfs(cfg, files['train'], refs, tmp_path/dest, 'cpu', node_cache=cache,
                                   protocol_id='synthetic-mrf-test')
    _, locks, fits = run('whole')
    original = training.blind._save_checkpoint
    def interrupt_after_save(path, record):
        original(path,record)
        raise InterruptedError()
    with monkeypatch.context() as m:
        m.setattr(training.blind,'_save_checkpoint',interrupt_after_save)
        with pytest.raises(InterruptedError):
            run('interrupted')
    _, next_locks, next_fits = run('interrupted')
    assert fits == next_fits and locks == next_locks
    for method in training.MRF_METHODS:
        paths = [tmp_path/d/'checkpoints'/method/'41/last.pt' for d in ('whole','interrupted')]
        records = [torch.load(p,weights_only=True) for p in paths]
        for key,state in records[0]['model'].items():
            torch.testing.assert_close(state,records[1]['model'][key],rtol=0,atol=0)
        assert fits[41][method]['selected'] == min(fits[41][method]['validation'],
                                                   key=lambda x:x['val_joint_brier'])['step']
    def never(*a,**k):
        raise AssertionError('Unnecessary validation forecast during pure resume')
    monkeypatch.setattr(training,'sample_forecast',never)
    run('whole')


def test_full_q6_probability_and_nll_gradient():
    from latentworld.b2_exact_mrf_and_q12 import MRFPotentials, design_matrix, exact_logits, state_digits
    gen = torch.Generator().manual_seed(91)
    u = torch.randn(1,6,4, dtype=torch.float64, generator=gen, requires_grad=True)
    pair = torch.randn(1,6,6,4,4, dtype=torch.float64, generator=gen, requires_grad=True)
    logits = exact_logits(MRFPotentials(u, pair, None), design_matrix(6,4,dtype=u.dtype))[0]
    states = state_digits(torch.arange(4096), 6, 4)
    reference = sum(u[0,j,states[:,j]] for j in range(6))
    for i in range(6):
        for j in range(i+1,6):
            reference = reference + pair[0,i,j,states[:,i],states[:,j]]
    logp, logref = (value.log_softmax(0) for value in (logits, reference))
    torch.testing.assert_close(logp, logref)
    assert abs(logp.exp().sum().item()-1) < 1e-12
    gradient = torch.autograd.grad(-logp[371], (u,pair))
    expected = torch.autograd.grad(-logref[371], (u,pair))
    for result, truth in zip(gradient, expected):
        torch.testing.assert_close(result, truth, atol=1e-11, rtol=1e-10)


def _parta_factor(draws, support, r=4):
    support = np.asarray(support)
    legal = np.zeros((len(support),r), bool)
    legal[np.arange(len(support))[:, None], support] = True
    return init_belief(np.asarray(draws), support, support >= 0, r,
                       epsilon=.25, beta=4, legal_sites=legal)


def _parta_enumerate(block):
    legal = block.legal_sites
    worlds = np.array(list(product_worlds(*(np.flatnonzero(sites) for sites in legal))))
    prob = np.ones(len(worlds))
    for ix, factor in zip(block.indices, block.factors):
        local = worlds[:, ix]
        p = factor.product[np.arange(len(ix)), local].prod(axis=1) * factor.fallback_weight
        for state, w in zip(factor.states, factor.weights):
            p[(local == state).all(axis=1)] += factor.empirical_weight*w
        prob *= p
    assert prob.sum() == pytest.approx(1)
    return Belief(worlds, prob, 1., legal/legal.sum(1,keepdims=True), legal, 0., legal)


def test_parta_factorized_route_pool_and_stopping_cost_match_cartesian_reference():
    a = _parta_factor([[0,0],[0,0],[1,1],[1,0]], [[0,1],[2,3]])
    b = _parta_factor([[0,1],[1,1],[1,0],[0,1]], [[0,2],[1,3]])
    groups = (np.array([2,0]), np.array([3,1]))
    block = BlockProduct(a,b,indices=groups)
    joint = _parta_enumerate(block)
    truth = joint.states[-1]
    scores = block.forecast_scores(truth)
    mask = np.all(joint.states == truth, axis=1)
    assert scores["joint_nll"] == pytest.approx(-np.log(joint.weights[mask].sum()))
    assert scores["joint_brier"] == pytest.approx(np.square(joint.weights-mask).sum())
    q, r = joint.product.shape
    coords = np.array([-2.,1.,9.,13.,0.])
    for dist in (np.zeros((r+1,r+1)), np.abs(coords[:,None]-coords[None,:])):
        for unknown in (np.ones(q, bool), np.isin(np.arange(q), groups[1])):
            visited = np.zeros(r, bool)
            routes = block.routes(r, unknown, visited, dist)
            ordinary = make_routes(joint,r,unknown,visited,dist)
            np.testing.assert_array_equal(routes,ordinary)
            expected = []
            for route in routes:
                cost = 0.
                for world, weight in zip(joint.states, joint.weights):
                    pos = r
                    for k, site in enumerate(route):
                        cost += weight*(1.+dist[pos,site])
                        pos = site
                        if np.isin(world[unknown],route[:k+1]).all():
                            break
                expected.append(cost)
            np.testing.assert_allclose(block.route_costs(routes,r,unknown,dist),expected,rtol=1e-13)
        # Physical decisions agree as well as the static route costs.
        x, y = no_ask_replay(block,truth,dist), no_ask_replay(joint,truth,dist)
        assert x == y
    # Different physical supports and a noncontiguous composite order must be respected.
    evidence = np.ones((q,r))
    evidence[2] = [0,1,0,0]
    p, after = block.condition(evidence)
    ref_p, ref = condition(joint,evidence)
    assert p == pytest.approx(ref_p)
    np.testing.assert_allclose(after.marginals(),ref.marginals(),atol=1e-14)


def test_parta_dual_owner_evidence_one_sided_intervention_and_block_null():
    # A0=u, A1=v, B0=v, B1=u for two independent fair bits. Learning the
    # OTHER owner's bit is informative even after conditioning on one's own.
    draws = np.array([[u,v,v,u] for u,v in product_worlds((0,1), repeat=2)])
    support = [[0,1],[2,3]]*2
    joint = _parta_factor(draws, support)
    block = BlockProduct(_parta_factor(draws[:,:2],support[:2]), _parta_factor(draws[:,2:],support[2:]))
    for truth, hits in (([0,3,1,2], [True,False]), ([1,3,1,3],[False,False]),
                        ([0,2,0,2],[True,True])):
        audit = common_site_audit({"clean_flow":joint, "block_product":block},np.array(truth),
                                  np.array([4,7,3,11]), np.array([0,0,1,1]),0)
        assert audit["owner_indices"] == [0,2] and audit["owner_ids"] == [4,3]
        assert audit["peer_ids"] == [7,11] and audit["hits"] == hits
        full = audit["methods"]["clean_flow"]
        assert min(full["cross_tv"]) > .3 and min(full["cross_log_gain"]) > 0
        assert max(audit["methods"]["block_product"]["cross_tv"]) < 1e-12
        np.testing.assert_allclose(audit["methods"]["block_product"]["cross_log_gain"],0.,atol=1e-15)

    # Both queried targets physically occupy the same site, so a single
    # inspection both retrieves them and pays just one unit.
    x = independent_belief([[1]], [[0]], [[True]], 1, floor=0, legal_sites=np.ones((1,1),bool))
    row = no_ask_replay(BlockProduct(x,x),np.array([0,0]),np.zeros((2,2)))
    assert row == dict(first_site=0,visits=1,travel_meters=0.,total_cost=1.,found_all=True)


def _parta_stats_fixture(house, seed, family):
    import numpy as np
    from latentworld import b2_mrf_statistics as stats

    a = list(range(6))
    b = list(range(12,18))
    q12 = [x for pair in zip(b, a) for x in pair]
    panels = {}
    for p, q in (("a",a), ("b",b), ("q12",q12)):
        q = np.array(q)
        support = (q % 6)[:, None]*4+np.arange(4)
        coupled = np.full(len(q), family=="linked") | ((q%6 < 4) & (family=="mixed"))
        i, j = np.triu_indices(len(q), k=1)
        cross = (q[i]<6) != (q[j]<6)
        overlap = (support[i,:,None] == support[j,None,:]).any(axis=(1,2))
        labels = coupled[i] & coupled[j] & ~cross
        strengths = np.where(cross, np.where(overlap, .3, .05), np.where(labels,.8,.01))
        baseline = {"a":20,"b":13,"q12":36}[p]
        costs = {stats.FLOW:baseline, stats.VANILLA:baseline+{"a":2,"b":3,"q12":11}[p]}
        if p == "a":
            costs.update({stats.UNGATED:baseline+3+house, stats.SELECTIVE:baseline+1})
        if p == "q12":
            costs[stats.BLOCK] = baseline+4
        methods = {}
        for m, c in costs.items():
            methods[m] = dict(forecast=dict(joint_nll=2., joint_brier=.9, single_top1=.2),
                              modes=dict(room_travel=dict(total_cost=c, visits=len(q), travel_meters=c-len(q),
                                                          first_site=0, found_all=True)))
            if p != "q12":
                methods[m]["modes"]["unit_check"] = dict(total_cost=6, visits=6, travel_meters=0,
                                                         first_site=0, found_all=True)
            if m in (stats.UNGATED,stats.SELECTIVE):
                methods[m]["exact"] = dict(joint_brier=.7, joint_nll=1.)
        owner = np.flatnonzero((support==0).any(1))
        peers = np.flatnonzero(~(support==0).any(1))
        audit = dict(site=0, owner_indices=owner.tolist(), owner_ids=q[owner].tolist(),
                     hits=[True]*len(owner), peer_indices=peers.tolist(), peer_ids=q[peers].tolist(), methods={})
        for method in methods:
            audit["methods"][method] = dict(tv=[.1]*len(peers), log_gain=[-.2]*len(peers))
            if p == "q12":
                audit["methods"][method].update(cross_tv=[0.]*len(peers),cross_log_gain=[0.]*len(peers))
        edges = dict(i=i.tolist(), j=j.tolist(), cross=cross.tolist(), overlap=overlap.tolist(),
                     label=labels.tolist(), strengths={stats.FLOW:strengths.tolist()})
        panels[p] = dict(methods=methods, query=q.tolist(), support=support.tolist(), coupled=coupled.tolist(),
                         edges=edges, audit=audit)
    return dict(house=house,seed=seed,step=10,family=family,redraw=True,panels=panels)


def test_parta_archive_clustered_primary_interaction_and_edge_peer_counts(tmp_path):
    import json
    import numpy as np
    from latentworld import b2_mrf_statistics as stats
    rows = [_parta_stats_fixture(h, s, ("linked","mixed","independent")[h//2])
            for h in range(6) for s in (41,42)]
    summary = stats.write_reports(tmp_path, iter(rows), 64)
    assert len(summary["primary"]) == 3
    assert summary["paired_records"]==12 and summary["households"]==summary["unique_tasks"]==6
    assert summary["primary"]["q6_ungated_minus_selective"]["mean"] == 4.5
    assert summary["primary"]["q6_ungated_minus_clean_flow"]["mean"] == 5.5
    q12 = summary["primary"]["q12_vanilla_minus_clean_flow"]
    assert q12["mean"] == 11 and q12["ci95"]==[11.,11.] and q12["p_centered"] == 1/65
    assert all(p["p_holm"] >= p["p_centered"] for p in summary["primary"].values())
    secondary = summary["secondary"]
    assert secondary["per_target_gap_interaction"]["mean"] == .5
    assert secondary["q12_block_product_minus_clean_flow"]["mean"] == 4
    assert "p_holm" not in secondary["per_target_gap_interaction"]
    counts = summary["edge_observations_including_seeds"]["q12"]
    assert counts == dict(within=12*30,cross_with_overlap=12*6,cross_without_overlap=12*30)
    auc = summary["mixed_edge_pooled"]["q12"][stats.FLOW]["mixed_within"]
    assert auc["auroc"] == auc["auprc"] == 1 and auc["edges"]==2*30 and auc["positives"]==2*12
    strength = summary["edge_strengths"]["q12"][stats.FLOW]
    assert np.isclose(strength["cross_with_overlap"]["mean_abs"]["mean"],.3)
    assert np.isclose(strength["cross_without_overlap"]["mean_abs"]["mean"],.05)
    assert summary["peers"]["q12"][stats.FLOW]["overall"]["tv"]["n"] == 12*10
    assert summary["peers"]["a"][stats.FLOW]["overall"]["tv"]["n"] == 12*5
    assert summary["peers"]["q12"][stats.BLOCK]["overall"]["cross_tv"]["mean"] == 0.
    family_ranks = summary["q12_all_edge_pooled"][stats.FLOW]
    assert family_ranks["linked_66"]["positives"] == 60
    assert family_ranks["independent_66"]["auroc"] is None and family_ranks["all_66"]["edges"] == 396
    assert summary["panels"]["a"][stats.UNGATED]["exact"]["joint_nll"]["mean"] == 1.
    assert json.loads((tmp_path/"b2_mrf_q12_summary.json").read_text()) == summary
    assert "Q12" in (tmp_path/"b2_mrf_q12_report.md").read_text()


def test_parta_report_rejects_invalid_cross_edge_and_censored_owners(tmp_path):
    import pytest
    from latentworld import b2_mrf_statistics as stats
    row = _parta_stats_fixture(0,41,"mixed")
    cross = row["panels"]["q12"]["edges"]["cross"]
    cross[0] = not cross[0]
    with pytest.raises(ValueError,match="Cross-block"):
        stats.write_reports(tmp_path,[row],64)
    cross[0] = not cross[0]
    row["panels"]["q12"]["audit"]["peer_ids"][0] = row["panels"]["q12"]["audit"]["owner_ids"][0]
    with pytest.raises(ValueError,match="exclude all"):
        stats.write_reports(tmp_path,[row],64)


def test_parta_paired_panels_global_id_alignment_shared_edges_and_exact_separation():
    from latentworld.b2_composite_replay import replay_episode

    sites = np.arange(24)
    supports = [sites.reshape(6,4), np.roll(sites,2).reshape(6,4)]
    qids = [np.arange(20,26), np.arange(40,46)]
    coupled = [np.array([1,1,1,1,0,0], bool), np.array([0,1,1,0,1,1],bool)]
    draws = np.tile(np.arange(4)[:,None], (2,6))
    order = np.array([5,9,1,7,3,2,11,6,0,8,10,4])
    panels = {}
    for i, name in enumerate(("a","b")):
        sup = supports[i]
        f = _parta_factor(draws,sup,24)
        panels[name] = dict(query=qids[i], truth=sup[:,0], coupled=coupled[i], support=sup,
                            beliefs={"clean_flow":f}, edge_scores={"clean_flow":np.full((6,6),i+1.)})
    exact = dict(joint_nll=7.,joint_brier=.75)
    panels["a"]["beliefs"]["exact_mrf_ungated"] = panels["a"]["beliefs"]["clean_flow"]
    panels["a"]["exact"] = {"exact_mrf_ungated":exact}
    composite = {}
    for key in ("query","truth","coupled","support"):
        composite[key] = np.concatenate([panels[s][key] for s in ("a","b")])[order]
    composite.update(beliefs={"clean_flow":_parta_factor(np.tile(draws,(1,2))[:,order],
                                                        composite["support"],24)},
                     edge_scores={"clean_flow":np.ones((12,12))})
    panels["q12"] = composite
    maps = {"room_travel":np.ones((25,25)) - np.eye(25), "unit_check":np.zeros((25,25))}
    report = replay_episode(panels,maps,"mixed")["panels"]
    assert report["a"]["methods"]["exact_mrf_ungated"]["exact"] == exact
    assert report["a"]["methods"]["exact_mrf_ungated"]["forecast"]["joint_nll"] != 7.
    for side in ("a","b"):
        arm = report[side]
        assert set(arm["methods"]["clean_flow"]["modes"]) == set(maps)
        assert len(arm["audit"]["peer_ids"]) == 5 and len(arm["edges"]["i"]) == 15

    full = report["q12"]
    assert set(full["methods"]["clean_flow"]["modes"]) == {"room_travel"}
    edge = full["edges"]
    cross = np.array(edge["cross"])
    assert len(cross) == 66 and cross.sum() == 36 and not np.asarray(edge["label"])[cross].any()
    np.testing.assert_array_equal(np.asarray(edge["strengths"]["block_product"])[cross], 0.)
    assert np.sum(np.asarray(edge["overlap"]) & cross) == 12
    assert len(full["audit"]["owner_ids"]) == 2 and len(full["audit"]["peer_ids"]) == 10
    assert max(full["audit"]["methods"]["block_product"]["cross_tv"]) < 1e-12
    for obj, hit in zip(full["audit"]["owner_ids"], full["audit"]["hits"]):
        ix = np.flatnonzero(composite["query"] == obj).item()
        assert hit == (composite["truth"][ix] == full["audit"]["site"])


def test_frozen_q6_a_draws_match_source_and_q12_bayes_uses_explicit_ids(tmp_path):
    from types import SimpleNamespace
    import b2_blind_training as training
    import b2_stage2_source as source_io
    from b2_mrf_forecasts import _forecast_panels, compose_queries
    from latentworld.b2_blind_interactive import prepare_split
    from latentworld.blind_routine_flow import BlindBayesianFilter, public_house
    from run_b2_blind_voi_confirmatory import configuration

    cfg = configuration(True)
    cache = tmp_path/'nodes'
    house = 8000004
    prefix, = prepare_split(tmp_path/'data', cache, 'val', 1, house, cfg)
    public = public_house(prefix)
    t = 1
    source = SimpleNamespace(cfg=cfg, classical=dict(blind_bayesian=dict(redraw_eff=.22),
        blind_chow_liu=dict(redraw_eff=.22, alpha=.05, mi_thresh=.02, beta=1., use_partial=False)))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        models = {m: source_io._new_model(cfg, m).eval() for m in training.MODEL_NAMES}
    queries = compose_queries(cfg, house, t+1, public['queries'][t])
    panels = _forecast_panels(prefix, t, queries, cache, models, {}, source, 41, 'cpu')
    for method, model in models.items():
        _, expected, _ = next(training.neural_predictions(model, method, [(prefix,t)], cfg, 41,
                                                         cfg['evaluation_samples'], 'cpu', node_cache=cache))
        np.testing.assert_array_equal(panels['a']['draws'][method], expected)
    p_all = BlindBayesianFilter(.22).probabilities(public['history'], np.arange(cfg['objects']), t)
    for name, query in queries.items():
        np.testing.assert_array_equal(panels[name]['bayes'], p_all[query])
        np.testing.assert_array_equal(panels[name]['support'], public['support'][query])
