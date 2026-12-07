"""Numerical references, information boundaries, and end-to-end CPU smoke for B*."""
from itertools import product
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bstar_io as io
import bstar_selector as selector
import bstar_run_fresh_e1_e2 as fresh
import bstar_run_e4_occlusion_filter as homer
import bstar_run_e5_timing as timing
from bstar_packed_tree import PackedGeneralBeliefs, replay_general_batch, scalar_first_site
from latentworld import v5_factorized_search as fs
from latentworld.v5_models import build_deployment
from v5_experiment_io import fingerprint
from v5_synthetic import base_belief, scalar_replay


def _path_likelihood(parent, child, hazard, eta):
    """Independent reference explicitly summing all maps and latent trajectories."""
    k = parent.shape[1]
    maps = np.array(list(product(range(k), repeat=k)))
    mass = 0.
    for z in product(range(k), repeat=len(parent)):
        p = 1/k
        for t, state in enumerate(z):
            if not parent[t, state]:
                p = 0
                break
            if t:
                p *= (1-hazard)*(state==z[t-1]) + hazard/k
        if p:
            emission = (1-eta)*child[np.arange(len(z))[:,None], maps[:,z].T] + eta*child.mean(1)[:,None]
            mass += p * emission.prod(0).mean()
    return mass


def test_exact_matched_null_and_censoring():
    allowed = np.ones((3,4,4), bool)
    allowed[0,0] = [1,0,0,0]
    allowed[1,0] = [1,1,0,0]
    allowed[2,0] = [0,1,0,0]
    allowed[:,1] = [[0,0,1,0],[1,0,1,1],[0,0,1,0]]
    allowed[1,2] = [1,0,1,0]
    a, b, ones = allowed[:,0], allowed[:,1], allowed[:,3]
    def sym(x, y):
        return (_path_likelihood(x,y,.2,.05) + _path_likelihood(y,x,.2,.05))/2
    actual = selector.matched_null_soft_map_llr(allowed,.2)
    assert actual[0,1] == pytest.approx(np.log(sym(a,b)/(sym(a,ones)*sym(b,ones))), abs=1e-12)
    np.testing.assert_array_equal(actual, actual.T)
    assert np.all(actual[3] == 0.) and np.all(actual.diagonal() == 0.)


def _partitions(items, cap):
    if not items:
        yield ()
        return
    head, *tail = items
    for part in _partitions(tail, cap):
        yield ((head,), *part)
        for i, block in enumerate(part):
            if len(block)<cap:
                yield (*part[:i], (head,*block), *part[i+1:])


@pytest.mark.parametrize("cap", [1, 3, 6])
def test_dp_matches_exhaustive_partitions(cap):
    rng = np.random.default_rng(57)
    scores = rng.normal(size=64)
    groups = selector.solve_bounded_subset_dp(scores,6,cap)
    def value(p):
        return sum(scores[sum(1<<i for i in b)] for b in p)
    assert value(groups) == pytest.approx(max(value(p) for p in _partitions(list(range(6)),cap)))
    assert max(map(len,groups))<=cap


def test_ratio_basis_and_width_limit():
    q = 12
    groups = (tuple(range(4)), tuple(range(4,8)), tuple(range(8,12)))
    edge = np.full((q,q), -.8)
    for group in groups:
        edge[np.ix_(group,group)] = 1.
    ev = dict(signed_bf=edge, gated_sync=2*edge, gated_cv=3*edge, gated_gate=-edge)
    phi = selector.build_subset_features(q,ev)
    np.testing.assert_allclose(phi[15], [3.,6.,9.,-3.,3.])
    np.testing.assert_array_equal(phi[[0,1,2,4095]],0)
    assert selector.solve_bounded_subset_dp(phi[:,0]-.1*phi[:,-1],q) == groups


@pytest.fixture(scope="module")
def synthetic():
    args = SimpleNamespace(fit_dir=ROOT/"runs/v5_shared_fits",device="cpu",smoke=True,seed=41)
    design = ("E1","random","local")
    model, sha = selector.load_frozen(args,design)
    house = selector.world(design,"train",0,smoke=True)
    return args, model, house, sha


def test_seal_prefixes_and_next_patrol_identity(synthetic):
    args, model, house, digest = synthetic
    assert fingerprint() == selector.FROZEN_V5_HASH
    path = args.fit_dir/"formal"/selector.FROZEN_V5_HASH/"E1-random-local"/"41/D1H1/model.pt"
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    pub = house.public
    base, draws, gate, last = selector.forecast(args,model,pub,5,16)
    _, doubled, _, _ = selector.forecast(args,model,pub,5,32)
    np.testing.assert_array_equal(draws,doubled[:16])
    ev = selector.causal_evidence_matched(pub,5,.2,draws,gate)
    before = selector.causal_evidence_matched(pub.prefix(5),5,.2,draws,gate)
    for key in ev:
        np.testing.assert_array_equal(ev[key],before[key])
    iu = np.triu_indices(6,1)
    np.testing.assert_allclose(ev["adj_llr"][iu], ev["llr"][iu]-np.log(5))
    np.testing.assert_allclose(ev["gated_cv"], ev["active_p"]*np.maximum(0,ev["split_half_cv_mi"]))
    qix = pub.queries[4]
    checked, seen = pub.history[5,qix].astype(bool).transpose(2,0,1)
    likelihood = np.ones_like(base.product)
    likelihood[np.arange(len(qix))[:,None],pub.support[qix]] = np.where(seen.any(1)[:,None],seen,~checked)
    gains = selector.observed_block_gains_bounded(base,pub,5)
    partition = ((0,2,3),(1,5),(4,))
    belief = fs.project_belief(base,partition)
    singleton = build_deployment("analytic_product",base)
    expected = np.log(belief.expectation(likelihood) / singleton.expectation(likelihood))
    assert sum(gains[sum(1<<i for i in b)] for b in partition) == pytest.approx(expected,abs=1e-12)
    with pytest.raises(ValueError):
        selector.observed_block_gains_bounded(base,pub,60)


def test_nested_menu_aliases_and_abstention(synthetic):
    args, model, house, _ = synthetic
    pub = house.public
    base, draws, gates, last = selector.forecast(args, model, pub, 5, 16)
    evidence = selector.causal_evidence_matched(pub, 5, .2, draws, gates)
    lock = dict(weights=np.zeros(5), lam=.05, lam_bf=.05, theta=np.zeros(8),
                tau_ctrl=0., tau_bstar=0., smoke=True)
    beliefs, parts, psi = selector.candidate_menu(base, evidence, last, pub.dist, lock, "cpu")
    _, _, control_psi = selector.candidate_menu(base,evidence,last,pub.dist,lock,
                                                "cpu",menu=selector.M_CTRL)
    for name in selector.M_CTRL:
        np.testing.assert_allclose(psi[name],control_psi[name],atol=1e-12)
    for name in ("analytic_product","bstar_05","bstar_10","bstar_15"):
        assert beliefs[name] is beliefs["analytic_product"]
        assert parts[name]==tuple((i,) for i in range(6))
        np.testing.assert_array_equal(psi[name],np.zeros(8))
    for menu in (selector.M_CTRL,selector.M_BSTAR):
        assert selector.choose_mode(menu,psi,lock)=="analytic_product"
    # Both policies see the same public predictions but have independently locked margins.
    fake = {k:np.zeros(8) for k in selector.M_BSTAR}
    fake["chow_liu_tree"][0] = 1.
    lock.update(theta=[-1.]+[0.]*7,tau_ctrl=1.)
    assert selector.choose_mode(selector.M_CTRL,fake,lock)=="analytic_product"
    assert selector.choose_mode(selector.M_BSTAR,fake,lock)=="chow_liu_tree"


def test_constrained_ridge_and_grid_match_reference():
    gram = np.diag([2.,4.,8.,2.,2.])
    rhs = np.array([-1.,2.,3.,-4.,3.])
    w, scale = selector._bounded_fit(gram,rhs,mass=2.)
    np.testing.assert_allclose(scale, np.sqrt(gram.diagonal()/2))
    expected = rhs/(gram.diagonal()+10.*scale**2)
    expected[[0,4]] = 0
    np.testing.assert_allclose(w,expected)
    rng = np.random.default_rng(414)
    scores, gain = rng.normal(size=(2,64))
    complexity = np.array([max(0,i.bit_count()-1) for i in range(64)])
    grid = np.linspace(0,2,101)
    reward = selector._grid_gains(scores,complexity,gain,6,grid)
    reference = []
    for lam in grid:
        p = selector.solve_bounded_subset_dp(scores-lam*complexity,6)
        reference.append(sum(gain[sum(1<<j for j in block)] for block in p))
    np.testing.assert_allclose(reward,reference)


def test_identical_joint_across_tree_and_different_partition_names():
    # The third object is independent of the perfectly coupled pair, also
    # after mixing in the uniform product tail. Three representations coincide.
    draws = np.array([(a,a,b) for a,b in product(range(2),repeat=2)]*3)
    support = np.tile(np.arange(2),(3,1))
    base = base_belief(draws,support,2)
    edge = np.array([[0,2,-1],[2,0,-1],[-1,-1,0]],float)
    evidence = dict(signed_bf=edge, gated_sync=edge*0, gated_cv=edge*0,
                    gated_gate=edge*0, split_half_cv_mi=edge*0)
    lock = dict(weights=[1.,0,0,0,0],lam=.25,smoke=True)
    dist = np.ones((3,3))-np.eye(3)
    menu, groups, psi = selector.candidate_menu(base,evidence,np.array([0,0,0]),dist,lock,"cpu")
    assert groups["bstar_10"]==((0,1),(2,))
    for name in ("chow_liu_tree","bstar_05","bstar_10","bstar_15"):
        assert menu[name] is menu["monolithic"]
        np.testing.assert_array_equal(psi[name],psi["monolithic"])


def test_q12_alias_check_avoids_exponential_enumeration():
    import time
    q = 12
    # Construct 12 objects where (0,1) are coupled and 2..11 are uniform independent over 4 sites each.
    grid = np.array(list(product(range(4), repeat=3)))  # 64 rows
    draws = np.zeros((256, q), dtype=int)
    draws[:, 0] = np.tile(np.arange(4), 64)
    draws[:, 1] = draws[:, 0]
    rng = np.random.default_rng(99)
    for col in range(2, q):
        draws[:, col] = rng.integers(0, 4, size=256)
    support = np.arange(q * 4).reshape(q, 4) % 24
    # Ensure distinct sites per object
    for i in range(q):
        support[i] = (4 * i + np.arange(4)) % 24
    base = base_belief(draws, support, 24)
    b_pair = fs.project_belief(base, ((0, 1),) + tuple((i,) for i in range(2, q)))
    b_same = fs.project_belief(base, ((0, 1),) + tuple((i,) for i in range(2, q)))
    supports = [np.flatnonzero(p > 0.0) for p in base.marginals()]
    t0 = time.perf_counter()
    assert selector._same_joint(b_pair, b_same, supports)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 250.0


def test_candidate_menu_preserves_higher_order_even_parity_without_false_alias():
    support = np.array([
        [7, 23, 14, 17],
        [2, 13, 11, 14],
        [2, 16, 8, 9],
        [6, 21, 12, 23],
        [4, 15, 16, 17],
        [1, 6, 10, 17],
    ], dtype=int)
    all_tuples = list(product(range(4), repeat=6))
    even_tuples = [t for t in all_tuples if sum(x in (2, 3) for x in t) % 2 == 0]
    slot_rows = np.array(even_tuples * 2, dtype=int)  # 4,096 draws with pure 6-way even parity
    base = base_belief(slot_rows, support, 24)
    supports = [np.flatnonzero(p > 0.0) for p in base.marginals()]
    b_prod = fs.project_belief(base, tuple((i,) for i in range(6)))
    b_mono = fs.project_belief(base, (tuple(range(6)),))
    assert not selector._same_joint(b_mono, b_prod, supports)

    edge = np.zeros((6, 6), dtype=float)
    evidence = dict(signed_bf=edge, gated_sync=edge, gated_cv=edge, gated_gate=edge, split_half_cv_mi=edge)
    lock = dict(weights=np.zeros(5), lam=0.05, lam_bf=0.05, theta=np.zeros(8),
                tau_ctrl=0.0, tau_bstar=0.0, smoke=True)
    dist = np.ones((25, 25), dtype=float) - np.eye(25)
    beliefs, _, _ = selector.candidate_menu(base, evidence, np.full(6, -1, dtype=int), dist, lock, "cpu")
    assert beliefs["monolithic"] is not beliefs["analytic_product"]

    even_phys = np.column_stack([support[i, np.asarray(even_tuples)[:, i]] for i in range(6)])
    assert np.isclose(beliefs["monolithic"].probabilities(even_phys).sum(), 0.99, atol=1e-12)
    assert np.isclose(beliefs["analytic_product"].probabilities(even_phys).sum(), 0.50, atol=1e-12)


@pytest.fixture
def beliefs():
    draws = np.array([[0,0,0],[0,1,0],[1,1,1],[1,1,1],[0,0,1],[1,0,1]])
    base = base_belief(draws,np.tile(np.arange(2),(3,1)),2)
    singles = ((0,),(1,),(2,))
    return [build_deployment("analytic_product",base), fs.project_belief(base,((0,2),(1,))),
            fs.chow_liu_tree(base),build_deployment("learned_clock_m2",base,partition=singles,
                                                    clock_reference=np.array([0,1,0]))]


def test_packed_mixture_tree_sequential_evidence_and_trajectory(beliefs):
    packed = PackedGeneralBeliefs(beliefs,"cpu")
    current = list(beliefs)
    for site, hits in [(0,[False,False,False]),(1,[True,False,False])]:
        evidence = np.ones((3,2))
        evidence[:,site] = .15
        evidence[hits] = 0
        evidence[hits,site] = .85
        references = [b.condition(evidence) for b in current]
        masses = packed.condition(torch.tensor(np.stack([evidence]*len(beliefs))))
        np.testing.assert_allclose(masses.numpy(),[z for z,_ in references],atol=1e-13)
        current = [b for _,b in references]
    dist = np.array([[0,1,2],[1,0,2],[2,2,0]],float)
    truths = np.tile([0,1,1],(len(beliefs),1))
    result = replay_general_batch(beliefs,truths,dist,[73]*len(beliefs),device="cpu")
    for b,y,r in zip(beliefs,truths,result):
        scalar = scalar_replay(b,y,dist,73,.85,.85,1,None,2,4)
        assert r["penalized_cost"] == scalar["penalized_cost"]
        assert r["trace"][0]["site"] == scalar_first_site(b,y,dist,.85,1,None,2,4)


def test_homer_same_tape_filters_and_coins(beliefs):
    truth = [1,1,1]
    arms = dict(zip(homer.PROBE_ARMS,(beliefs[1],beliefs[2],beliefs[0])))
    gates = np.array([.85,1.])
    event = dict(site=0, step=1, visit=1,physical_site_id=17, active=[True]*3,
                 detected=[False]*3,support_count=3)
    rows = list(homer.posterior_probe_rows(arms,truth,[event],d=.85,env_gate=gates))
    assert len(rows)==6 and all(r["eligible_peers"]==3 for r in rows)
    p = {r["filter"]:r for r in rows if r["arm"]=="analytic_product"}
    assert p["exact_shared_filter"]["posterior_nll"] != p["matched_indep_filter"]["posterior_nll"]
    # No gated cabinet on the identical tape means there is no eligible comparison.
    assert not list(homer.posterior_probe_rows(arms,truth,[event],d=.85,env_gate=np.ones(2)))
    dist = np.array([[0,1,2],[1,0,2],[2,2,0]],float)
    settings = dict(plan_det=.85,plan_gate=gates,env_det=.85,env_gate=gates,
                    physical_site_ids=[17,117],horizon=1,return_trace=True)
    exact = homer.fixed_env_occlusion_replay(beliefs[0],truth,dist,345,filter_det=.85,filter_gate=gates,**settings)
    indep = homer.fixed_env_occlusion_replay(beliefs[0],truth,dist,345,filter_det=.85*gates,filter_gate=1.,**settings)
    assert exact["trace"] == indep["trace"]


def test_statistics_and_protected_paths():
    assert fresh.sign_flip([-2.,-1.,0.]) == .25
    assert fresh.sign_flip([0.,0.]) == 1.
    assert fresh.sign_flip([0.,0.],margin=.25) == .25
    tests = [dict(p_raw=p) for p in (.005,.022,.19,.008,.04)]
    fresh.holm(tests,True)
    np.testing.assert_allclose([r["p_holm"] for r in tests],[.025,.066,.19,.032,.08])
    for p in (ROOT/"runs/v5_shared_fits/file", ROOT/"results/2026-12-06_v5_e4_homer/folds"):
        with pytest.raises(ValueError):
            io.ensure_writable(p)
    assert io.portable(ROOT/"docs/V5_PROTOCOL.md")=="docs/V5_PROTOCOL.md"
    assert "/gpfs" not in io.portable(Path("/gpfs/external/location"))
    assert len(timing.CASES)==18 and len(set(timing.CASES))==18
    assert set(timing.MODES) >= {"adaptive_regime_control","clock_m2_singleton","chow_liu_tree","reencode"}


@pytest.fixture(scope="module")
def smoke_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("bstar-smoke")


def _cli(name, directory, *extra):
    cmd = [sys.executable,"-B",str(ROOT/"scripts"/("bstar_run_"+name+".py")),"--smoke",
           "--output-dir",str(directory/name),"--lock-dir",str(directory/"locks"),*extra]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    run = subprocess.run(cmd,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    assert run.returncode==0,run.stdout


@pytest.mark.parametrize("suite",["fresh_e1_e2","e4_occlusion_filter","e5_timing"])
def test_cpu_smoke_cli_and_aggregation(smoke_dir,suite):
    _cli(suite,smoke_dir)
    _cli(suite,smoke_dir,"--aggregate")
    path = smoke_dir/suite
    summary = json.loads((path/"summary.json").read_text())
    rows = [json.loads(line) for line in (path/"rows.jsonl").read_text().splitlines()]
    assert rows and len(rows)==summary["rows"]
    for artifact in path.rglob("*.json*"):
        content = artifact.read_text()
        assert "/gpfs/" not in content and ROOT.parent.name not in content
    report = summary["report"]
    if suite=="fresh_e1_e2":
        assert len(rows)==261
        assert not report["confirmatory_cohort_complete"]
        assert [r["test"] for r in report["tests"]]==["H1","H2","H3","H4","H5"]
        assert all(r["reject_005"] is None for r in report["tests"])
        h5=report["tests"][-1]
        assert h5["p_raw"]==max(v["p_raw"] for v in h5["components"].values())
        assert len(report["contrasts"])==39
        assert all(r["draw_count"]==r["selector_draw_count"] for r in rows)
        assert all(r["first_site"] is not None and r["marginal_error"]<1e-12 for r in rows)
        assert all("predictive_partition_recovery" in r for r in rows if r["deployment"]=="bstar_decision")
        locks = list((smoke_dir/"locks").rglob("bstar-lock.json"))
        assert len(locks)==6
        for lock in locks:
            record = json.loads(lock.read_text())
            assert record["tau_ctrl"]>=0 and record["tau_bstar"]>=0
            assert len(record["checkpoint_sha256"])==64
            assert (record["partition_fit_households"],record["lambda_households"],
                    record["decision_households"],record["decision_folds"])==(2,1,2,2)
            assert record["dev_world_seed"]==52017 and record["smoke"]
            assert .0<=record["lam"]<=.05 and .0<=record["lam_bf"]<=.05
            assert all(w>=0 for w in record["weights"][:3]) and record["weights"][4]<=0
        # A rerun validates the completed shard and consumes no new worlds or source rollouts.
        shard, = (path/"shards").glob("*.jsonl")
        before = (shard.stat().st_mtime_ns,shard.read_bytes())
        _cli(suite,smoke_dir)
        assert (shard.stat().st_mtime_ns,shard.read_bytes())==before
    elif suite=="e5_timing":
        assert len(rows)==32
        assert all(r["scalar_reference"] is not None for r in rows if r["mode"]!="reencode")
        assert len(report["case_panel"])==1
    else:
        assert any(r["experiment"]=="closed_loop" for r in rows)
        assert any(r["experiment"]=="posterior_probe" for r in rows)
        assert any(r["experiment"]=="stationarity" for r in rows)
    assert fingerprint()==selector.FROZEN_V5_HASH
