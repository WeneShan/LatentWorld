"""Blind B2 collection, decision-theoretic controls and end-to-end acceptance tests."""
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from latentworld import b2_blind_interactive as b2native
from latentworld.complex_routines import complex_public_inspections


from functools import lru_cache

from latentworld.active_search import permute_marginals_exact
from latentworld.voi_query_planner import (
    condition, independent_belief, init_belief, make_routes, probe_substitute,
    run_episode, run_policy_sweep, score_queries,
)


def _tiny_b2_cfg():
    path = Path(b2native.__file__).resolve().parents[2] / "configs" / "complex_routines_v2.json"
    cfg = json.loads(path.read_bytes())
    return dict(cfg, steps=6, times=[3, 6])


def test_sgm_b2_replay_and_atomic_regeneration(tmp_path):
    cfg = _tiny_b2_cfg()
    data, cache = tmp_path / "dataset", tmp_path / "node_cache"
    prefixes = b2native.prepare_split(data, cache, "train", 3, 7100000, cfg)
    assert [p.parent.name for p in prefixes] == ["7100000", "7100001", "7100002"]
    for prefix, family in zip(prefixes, ("linked", "mixed", "independent")):
        tape = json.loads(gzip.decompress(prefix.with_suffix(".public.json.gz").read_bytes()))
        labels = json.loads(gzip.decompress(prefix.with_suffix(".labels.json.gz").read_bytes()))
        assert labels["family"] == family
        assert not {"family", "target", "initial", "coupled", "mode_maps"} & tape.keys()
        obs = complex_public_inspections(tape)
        # Inspection at t observes target[t-1] (or initial); target[t] is post-transition.
        pre = np.array([labels["initial"], *labels["target"][:-1]])
        true_slot = pre[..., None] == np.array(tape["support"])
        np.testing.assert_array_equal(obs[..., 1], true_slot & obs[..., 0].astype(bool))
        assert all(np.unique(np.array(tape["support"])[q]).size == 24 for q in tape["queries"])
        assert all(np.bincount(loc, minlength=24).max() <= cfg["capacity"] for loc in labels["target"])
    p = prefixes[0]
    artifacts = [p.with_suffix(".public.json.gz"), p.with_suffix(".labels.json.gz"),
                 cache / "train" / "7100000.pt"]
    expected = [hashlib.sha256(path.read_bytes()).hexdigest() for path in artifacts]
    for path in artifacts:
        path.write_bytes(b"corrupt")
    b2native.prepare_split(data, cache, "train", 3, 7100000, cfg)
    assert expected == [hashlib.sha256(path.read_bytes()).hexdigest() for path in artifacts]
    tensors = torch.load(artifacts[2], weights_only=True)
    assert tensors["objects"].shape == (6, 48, 48)
    assert tensors["furniture"].shape == (6, 24, 48)
    assert json.loads((data / "train" / "manifest.json").read_text())["layouts"] == 3


def test_sgm_prior_excludes_furniture_with_only_zero_weight_children():
    graphs, _, prior = b2native._sgm()
    kind = graphs.NodeType
    # The vendored detailed prior includes room->site mass with zero usable object mass.
    traps = []
    for room in prior.get_nodes(kind.ROOM):
        eligible = []
        for edge in b2native._positive_edges(room, kind.FURNITURE):
            site = edge.node2
            if b2native._positive_edges(site, kind.OBJECT):
                eligible.append(site)
            elif site.get_edges_from_me():
                traps.append(site)
        assert eligible
    assert traps, "Fixture must exercise the zero-sum placement trap in the vendor graph"


def test_b2_nodes_causal_and_public_input_only():
    tape, _ = b2native.generate_b2_house(7200001, _tiny_b2_cfg(), "mixed")
    expected = b2native.encode_public_nodes(tape)
    modified = deepcopy(tape)
    for key in ("queries", "reset", "family", "initial", "target", "coupled", "mode_maps", "seed"):
        modified[key] = object()  # fails loudly if passed to a hash or tensor constructor
    for key, result in b2native.encode_public_nodes(modified).items():
        torch.testing.assert_close(result, expected[key], rtol=0, atol=0)
    for step in modified["windows"][3:]:
        for i in step:
            modified["steps"][i]["observation"]["records"] = []
    changed = b2native.encode_public_nodes(modified)
    prefix = b2native.encode_public_nodes(modified, through_step=2)
    for key, matrix in expected.items():
        torch.testing.assert_close(changed[key][:3], matrix[:3], rtol=0, atol=0)
        torch.testing.assert_close(prefix[key], matrix[:3], rtol=0, atol=0)
        torch.testing.assert_close(changed[key][..., :32], matrix[..., :32], rtol=0, atol=0)
    assert not torch.equal(changed["objects"][3:, :, 32:], expected["objects"][3:, :, 32:])


def test_b2_geodesics_follow_public_containment_edges():
    tape, _ = b2native.generate_b2_house(7200002, _tiny_b2_cfg(), "independent")
    mats = b2native.cost_maps(tape)
    room = mats["room_travel"]
    np.testing.assert_array_equal(mats["unit_check"], np.zeros((25, 25)))
    np.testing.assert_array_equal(room[:24, 24], np.full(24, 5.25))
    np.testing.assert_array_equal(np.diag(room), 0.)
    np.testing.assert_array_equal(room, room.T)
    for i in range(24):
        assert (room[i, :24] == 3.5).sum() == 5
        assert (room[i, :24] == 10.5).sum() == 18
    order = np.random.default_rng(53).permutation(24)
    tape["candidates"] = [tape["candidates"][i] for i in order]
    matrix_order = np.r_[order, 24]
    np.testing.assert_array_equal(b2native.cost_maps(tape)["room_travel"], room[np.ix_(matrix_order, matrix_order)])
    tape["context"]["edges"].append(deepcopy(tape["context"]["edges"][-1]))
    with pytest.raises(ValueError, match="Multiple room edges"):
        b2native.cost_maps(tape)


def test_b2_public_and_private_hashes_stable_across_processes(tmp_path):
    import os
    import subprocess
    import sys
    command = """from pathlib import Path
import json, sys
from latentworld.b2_blind_interactive import prepare_split
cfg = json.loads(Path('configs/complex_routines_v2.json').read_text())
root = Path(sys.argv[1])
p, = prepare_split(root/'dataset', root/'node_cache', 'test', 1, 7800000, dict(cfg, steps=4, times=[3]))
print(json.dumps(json.loads((p.parent/'complete.json').read_bytes())['sha256'], sort_keys=True))
"""
    sums = []
    for seed in (101, 202):
        env = dict(os.environ, PYTHONHASHSEED=str(seed))
        run = subprocess.run([sys.executable, "-c", command, str(tmp_path / str(seed))],
                             cwd=Path(b2native.__file__).resolve().parents[2], env=env,
                             check=True, capture_output=True, text=True)
        sums.append(json.loads(run.stdout))
    assert sums[0] == sums[1]


def _b2_legal(support, r):
    legal = np.zeros((len(support), r), dtype=bool)
    legal[np.arange(len(support))[:, None], support] = True
    return legal


def test_b2_soft_floor_is_legal_and_routes_use_unresolved_positive_union():
    support = np.array([[0, 1], [3, 4]])
    legal = _b2_legal(support, 6)
    valid = np.ones_like(support, dtype=bool)
    draws = np.zeros((64, 2), dtype=int)
    point = np.array([[1., 0.], [1., 0.]])
    dist = np.zeros((7, 7))
    for b in (init_belief(draws, support, valid, 6, epsilon=.02, legal_sites=legal),
              independent_belief(point, support, valid, 6, floor=.1, legal_sites=legal)):
        assert (b.product[~legal] == 0).all() and (b.marginals()[legal] > 0).all()
        assert (b.marginals()[~legal] == 0).all()
        evidence = np.ones((2, 6))
        evidence[:, 1] = 0   # both miss at site 1
        _, after = condition(b, evidence)
        assert np.array_equal(after.legal_sites, legal)
        # Even without a visited bit, probability zero is sufficient to exclude a site.
        routes = make_routes(after, 6, [1, 0], np.zeros(6, bool), dist)
        assert np.array_equal(routes, [[0]])
        e = np.ones((2, 6))
        e[0] = np.eye(6)[5]   # unreachable, even on an otherwise empty empirical branch
        assert condition(b, e) == (0., None)

    # Full-map semantics permit an OOS answer when there is no public legal constraint.
    homer = init_belief(draws, support, valid, 6, epsilon=.02)
    assert homer.marginals()[0, 5] > 0
    assert make_routes(homer, 6, [1, 0], np.zeros(6, bool), dist).shape[1] == 6
    with pytest.raises(ValueError, match="outside"):
        init_belief(draws + 1, support, valid, 6, epsilon=.02,
                    legal_sites=_b2_legal(support[:, :1], 6))


def _exact_unit_bellman(worlds, fee, budget):
    """Tiny reference: enumerate visit observations and paid answers over equiprobable worlds."""
    truth = np.asarray(worlds)
    sites = np.unique(truth)

    @lru_cache(maxsize=None)
    def optimal(alive, visited, remaining):
        candidates = truth[list(alive)]
        if np.isin(candidates, visited).all():
            return 0.0

        def continuation(labels, after_visit, after_budget):
            branches = {}
            for idx, label in zip(alive, labels):
                branches.setdefault(tuple(np.atleast_1d(label)), []).append(idx)
            return sum(len(ids) / len(alive) * optimal(tuple(ids), after_visit, after_budget)
                       for ids in branches.values())

        action_costs = [1 + continuation(candidates == site, tuple(sorted((*visited, site))), remaining)
                        for site in sites if site not in visited and (candidates == site).any()]
        if remaining:
            action_costs += [fee + continuation(col, visited, 0)
                             for col in candidates.T if len(np.unique(col)) > 1]
        return min(action_costs)

    return optimal(tuple(range(len(truth))), (), budget)


def test_b2_small_exact_bellman_and_uniform_probe_bound_on_every_truth():
    # A latent index places both targets at separate matching cabinets; a visit
    # reveals hits/misses and a paid perfect answer never itself retrieves anything.
    support = np.arange(8).reshape(2, 4)
    worlds = support.T
    for c in (2., 3., 4.):
        v0 = _exact_unit_bellman(worlds, c, 0)
        v1 = _exact_unit_bellman(worlds, c, 1)
        assert v0 == pytest.approx(3.5)
        assert v1 == pytest.approx(v0)
    assert _exact_unit_bellman(worlds, .5, 1) == pytest.approx(2.5)

    draws = np.tile(np.arange(4)[:, None], (256, 2))
    belief = init_belief(draws, support, support >= 0, 8, epsilon=.001,
                         legal_sites=_b2_legal(support, 8))
    dist = np.zeros((9, 9))
    for truth in worlds:
        paid = run_episode(belief, truth, dist, 8, ask_cost=2, return_trace=True)
        # This open-loop route-value heuristic actually asks, unlike adaptive Bellman.
        assert paid["asks"] == 1
        probe = probe_substitute(paid, belief, truth, dist, 8, ask_cost=2,
                                 cost_model="unit_check")
        assert probe["permutations"] == 24 and probe["asks"] == 0 and probe["found_all"]
        assert probe["probe_checks"] == pytest.approx(2.5)
        assert probe["cost_minus_paid"] == pytest.approx(probe["total_cost"]-paid["total_cost"])
        assert probe["cost_minus_paid"] <= 1.5-2 + 1e-10
        assert probe["visits"] == pytest.approx(probe["total_cost"])
        never = run_episode(belief, truth, dist, 8, ask_budget=0, return_trace=True)
        assert probe_substitute(never, belief, truth, dist, 8, ask_cost=2)["cost_minus_paid"] == 0


def test_b2_coupled_positive_room_voi_and_did_on_matched_1024_draw_marginals():
    # Four equally likely modes. Five objects move together; the sixth occupies
    # the next room cyclically. Only each object's four distinct sites are legal.
    q, k = 6, 4
    r = q * k
    support = np.arange(q)[:, None] + q * np.arange(k)
    modes = (np.arange(k)[:, None] + np.array([0, 0, 0, 0, 0, 1])) % k
    draws = np.tile(modes, (256, 1))
    shuffled = permute_marginals_exact(draws, np.random.default_rng(417))
    for j in range(q):
        np.testing.assert_array_equal(np.bincount(shuffled[:, j]), np.bincount(draws[:, j]))
    joint, control = [init_belief(x, support, support >= 0, r, epsilon=.001,
                                  legal_sites=_b2_legal(support, r)) for x in (draws, shuffled)]
    np.testing.assert_array_equal(control.marginals(), joint.marginals())
    room_id = np.arange(r) // q
    dist = np.full((r+1, r+1), 5.25)
    dist[:r, :r] = np.where(room_id[:, None] == room_id, 3.5, 10.5)
    np.fill_diagonal(dist, 0.)
    unfound = np.ones(q, bool)
    routes = make_routes(joint, r, unfound, np.zeros(r, bool), dist)
    assert score_queries(joint, routes, r, unfound, dist).voi.max() > 6
    delta = []
    for model in (joint, control):
        savings = []
        for mode in modes:
            truth = support[np.arange(q), mode]
            rows = run_policy_sweep(model, truth, dist, r,
                                    policies={"paid": ("voi", 6, 6), "base": ("none", 0, 0)})
            savings.append(rows["base"]["total_cost"] - rows["paid"]["total_cost"])
        delta.append(np.mean(savings))
    assert delta[0] > 0 and delta[0] - delta[1] > 0


def test_preregistered_full_panel_and_house_stratification():
    import run_b2_blind_voi_confirmatory as driver

    cfg = driver.configuration(False)
    assert (cfg['train'], cfg['val'], cfg['test']) == (192, 48, 192)
    assert cfg['offsets'] == {'train':7100000, 'val':7200000, 'test':7800000}
    assert len(cfg['seeds']) * cfg['test'] * len(cfg['times']+cfg['ordinary_eval']) == 3456
    assert cfg['evaluation_samples'] == 1024 and cfg['selection_samples'] == 256
    assert cfg['updates'] == 4000 and cfg['seeds'] == [41,42,43]
    assert driver.PRIMARY == {'unit_check': 2, 'room_travel': 6}
    weights = driver.bootstrap_weights(['linked']*64+['mixed']*64+['independent']*64, 128)
    np.testing.assert_allclose(weights.reshape(128,3,64).sum(axis=2), 1/3)
    assert np.any(weights == 0)
    points = np.array([[[1, 4, 10],[.5, 6, 15],[.5, 8, 18],[0, 10, 20]]])
    np.testing.assert_allclose(driver.interpolate_curves(points,.5), [[8,18]])
    np.testing.assert_allclose(driver.interpolate_curves(points,.75), [[6,14]])


def test_b2_cpu_script_smoke_and_resume(tmp_path):
    import os
    import subprocess
    import sys
    import run_b2_blind_voi_confirmatory as driver

    run = tmp_path / 'smoke'
    cmd = [sys.executable, driver.__file__, '--cpu-smoke', '--run', str(run)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MPLCONFIGDIR=str(tmp_path/'matplotlib'))
    subprocess.run(cmd, env=env, check=True, timeout=180)
    assert (run / 'b2_voi_report.md').read_text().startswith('# Benchmark 2 CPU smoke test')
    protocol = json.loads((run/'b2_protocol.json').read_bytes())
    assert protocol['config']['smoke'] and len(protocol['fits']['41']) == 4
    with gzip.open(run/'b2_episodes.jsonl.gz','rt') as f:
        rows = [json.loads(line) for line in f]
    assert len({(r['house'],r['step'],r['seed']) for r in rows}) == 6
    for r in rows:
        models = r['methods']
        assert set(models) == set(driver.METHODS)
        assert models['slate_entropy']['draws_sha256'] == models['clean_flow']['draws_sha256']
        for mode, prices in driver.COSTS.items():
            a, b = (models[m]['modes'][mode] for m in ('clean_flow','slate_entropy'))
            assert a['no_ask'] == b['no_ask']
            assert set(a['paid']) == set(map(str,prices))
            assert all(row['found_all'] and row['asks'] <= 1 and 'probe_cost' in row for row in a['paid'].values())
    s = json.loads((run/'b2_paired_summary.json').read_bytes())
    assert s['unique_tasks'] == 6 and s['households'] == 3
    assert 'clean_flow' in s['mixed_gate_times_relation']
    for mode in driver.COSTS:
        c = driver.PRIMARY[mode]
        raw = [driver.metrics(r,mode)[f'clean_flow/{c}/DiD'] for r in rows]
        metric = s['mechanisms'][mode]['overall']['metrics'][f'clean_flow/{c}/DiD']
        assert metric['mean'] == pytest.approx(np.mean(raw))
    rate = json.loads((run/'b2_rate_curve.json').read_bytes())
    assert 'slate_entropy' in rate['room_travel']['competitor_minus_clean_at_matched_rate']['0.25']
    shards = sorted((run/'paired_shards').rglob('*.json.gz'))
    assert len(shards) == 3
    unchanged = shards[0].stat().st_mtime_ns
    shards[1].unlink()
    shards[2].unlink()  # interrupt after 1 of 3 completed households, then resume with 2 spawn workers
    subprocess.run([*cmd, '--eval-workers', '2'], env=env, check=True, timeout=180)
    assert shards[0].stat().st_mtime_ns == unchanged
    with gzip.open(run/'b2_episodes.jsonl.gz','rt') as f:
        assert [json.loads(line) for line in f] == rows
