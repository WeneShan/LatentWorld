"""Frozen B2 Stage 2 decision rules, evidence audits and resumable execution."""
import gzip
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from latentworld import b2_stage2_replay as s2_replay
from latentworld.voi_query_planner import init_belief, run_episode, run_policy_sweep


def test_closed_loop_threshold_endpoints_and_validation_provenance():
    import run_b2_stage2_calibration as runner

    methods = {}
    for method in runner.ALL_METHODS:
        methods[method] = {}
        for mode in runner.COSTS:
            grid = runner.replay.grid_for(method, mode)
            assert len(set(grid)) == 15 and grid[0] == -1 and grid[-1] == 1e5
            # Two trigger patterns. Asking saves exactly 2 units before paying.
            outcomes = [dict(asks=1, ask_object=2, ask_visit=0, total_cost=3.)
                        for _ in grid[:-1]] + [dict(asks=0, ask_object=-1, ask_visit=-1, total_cost=5.)]
            methods[method][mode] = {'grid':{str(p):outcomes for p in runner.P_LEVELS}}
    row = dict(seed=41, split='val', methods=methods)
    locks, diagnostics = runner.fit_seed_thresholds([row])
    for name in methods:
        tau = locks[name]['unit_check']['0.0']
        assert tau['1'] == runner.replay.grid_for(name, 'unit_check')[-2]
        assert tau['2'] == 1e5
        assert diagnostics[name]['unit_check']['0.0']['distinct_trigger_behaviors'] == 2
        assert locks[name]['room_travel']['0.4']['6'] == 1e5
    with pytest.raises(ValueError, match='validation'):
        runner.fit_seed_thresholds([dict(row, split='test')])


def test_stage2_cpu_smoke_parallel_partial_resume(tmp_path):
    import run_b2_stage2_calibration as driver

    run = tmp_path / 'out'
    source = tmp_path / 'frozen'
    cmd = [sys.executable, driver.__file__, '--run', str(run), '--source-run', str(source), '--cpu-smoke']
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', MPLCONFIGDIR=str(tmp_path / 'mpl'))
    subprocess.run(cmd, env=env, check=True, timeout=300)
    files = ('b2_stage2_episodes.jsonl.gz', 'b2_stage2_report.md', 'stage2_validation_locks.json',
             'b2_stage2_first_visit_shift.json', 'b2_stage2_paired_summary.json',
             'b2_stage2_nonresponse.json', 'b2_stage2_protocol.json', 'b2_stage2_calibration.json')
    before = {name:(run/name).read_bytes() for name in files}
    protocol = json.loads(before['b2_stage2_protocol.json'])
    assert protocol['smoke'] and protocol['paired_records'] == protocol['validation_records'] == 6
    assert set(protocol['test_family_counts'].values()) == {1}
    rows = [json.loads(line) for line in gzip.decompress(before[files[0]]).splitlines()]
    assert len({(r['seed'], r['house'], r['step']) for r in rows}) == 6
    assert all(7900000 <= r['house'] <= 7900002 and r['split'] == 'test' for r in rows)
    locks = json.loads(before['stage2_validation_locks.json'])
    assert set(locks['by_seed']['41']) == set(driver.ALL_METHODS)
    assert len(json.loads(before['b2_stage2_paired_summary.json'])['primary']) == 3
    complete = sorted((run/'shards'/'test'/'41').glob('*.json.gz'))
    assert len(complete) == 3
    unchanged = complete[0].stat().st_mtime_ns
    for f in complete[1:]:
        f.unlink()
    (run/'shards'/'val'/'41'/'7200001.json.gz').unlink()
    subprocess.run([*cmd, '--eval-workers', '2'], env=env, check=True, timeout=300)
    assert complete[0].stat().st_mtime_ns == unchanged
    assert {name:(run/name).read_bytes() for name in files} == before


def test_stage2_formal_source_authenticated_readonly():
    import pytest
    import b2_stage2_source as src

    if not (src.DEFAULT_SOURCE / 'b2_protocol.json').is_file():
        pytest.skip('Archived Stage 1 checkpoints are not installed in this checkout')
    protocol = src.DEFAULT_SOURCE / 'b2_protocol.json'
    before = protocol.stat().st_mtime_ns
    source = src.verify_source(src.DEFAULT_SOURCE)
    assert protocol.stat().st_mtime_ns == before
    assert len(source.manifest) == 17 and source.manifest_sha256 == src.FORMAL_MANIFEST_SHA256
    assert len(source.validation_prefixes) == 48 and set(source.locks) == {41, 42, 43}
    assert all('/test/' not in str(p) for p in source.validation_prefixes)
    assert all(name.endswith('last.pt') for name in source.manifest if name.startswith('checkpoints/'))


def test_stage2_source_replays_selected_forecasts_without_training(tmp_path, monkeypatch):
    import pickle
    import numpy as np
    import pytest
    import torch
    import b2_stage2_source as src
    import run_b2_blind_voi_confirmatory as stage1
    from latentworld.voi_query_planner import forecast_scores

    def training_forbidden(*args, **kwargs):
        raise AssertionError('Stage 2 attempted to train or select new source parameters')

    for name in ('train_model', 'lock_smoothing', 'lock_baselines'):
        monkeypatch.setattr(src.training, name, training_forbidden)
    fixture = tmp_path / 'fixture'
    fixture.mkdir()
    root = src.create_smoke_source(fixture)
    source = src.verify_source(root, smoke=True)
    seed = 41
    models = src.load_models(source, seed, 'cpu')
    assert all(not model.training and not any(p.requires_grad for p in model.parameters())
               for model in models.values())
    cache = root / 'node_cache'
    prefix = source.validation_prefixes[0]
    bundle = pickle.loads(pickle.dumps(src.predict_house_bundle(source, seed, models, prefix, cache, 'cpu')))
    # Independent reference from the original evaluator's public sampling, seed and smoothing paths.
    original = stage1.evaluate_house(prefix, seed, models, source.classical, source.locks[seed],
                                     source.cfg, cache, 'cpu')
    for episode, reference in zip(bundle['episodes'], original, strict=True):
        frozen, hashes = src.build_beliefs(episode, source.locks[seed], return_hashes=True)
        assert hashes['slate_entropy_15'] == hashes['clean_flow']
        assert all(hashes[m] == reference['methods'][m]['draws_sha256'] for m in frozen)
        assert len(frozen) == 8 and set(frozen) == set(reference['methods']) - {'slate_entropy'}
        without_labels = {k: v for k, v in episode.items() if k not in ('truth','family','timing','coupled')}
        blind = src.build_beliefs(without_labels, source.locks[seed])
        for m, b in frozen.items():
            np.testing.assert_array_equal(b.states, blind[m].states)
            np.testing.assert_array_equal(b.product, blind[m].product)
            assert forecast_scores(b, episode['truth']) == pytest.approx(reference['methods'][m]['forecast'])
        for clean in ('clean_flow', 'clean_ar'):
            np.testing.assert_allclose(frozen[clean].marginals(), frozen[clean+'_shuffled'].marginals(),
                                       atol=2e-14, rtol=0)
    with pytest.raises(ValueError, match='fresh held-out'):
        src.predict_house_bundle(source, seed, models, root/'dataset/test/7800000/controlled', cache, 'cpu')
    # Tamper with the chosen tensor while leaving the source protocol inference_id untouched.
    path = root / 'checkpoints/clean_flow/41/last.pt'
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    checkpoint['best_model']['logit_hazard'] += 1
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match='inference identity'):
        src.verify_source(root, smoke=True)


def test_stage2_corrupt_validation_cache_is_detected_without_repair(tmp_path):
    import pytest
    import b2_stage2_source as src

    root = src.create_smoke_source(tmp_path / 'fixture')
    source = src.verify_source(root, smoke=True)
    first = source.validation_prefixes[0]
    bad = root / 'node_cache' / 'val' / (first.parent.name + '.pt')
    bad.write_bytes(b'tampered')
    with pytest.raises(ValueError, match='artifact checksum'):
        src.verify_source(root, smoke=True)
    assert bad.read_bytes() == b'tampered'



def _stage2_toy_belief():
    support = np.array([[0, 1], [2, 3]])
    legal = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=bool)
    draws = np.tile(np.array([[0, 0], [1, 1]]), (512, 1))
    belief = init_belief(draws, support, np.ones_like(support, bool), 4,
                         legal_sites=legal, epsilon=.01)
    coords = np.array([-10., 10., -11., 11., 0.])
    return belief, np.array([0, 2]), np.abs(coords[:, None] - coords[None])


def test_stage2_lazy_environment_coin_is_shared_and_discount_cannot_see_it():
    belief, truth, dist = _stage2_toy_belief()
    rng = np.random.default_rng(47)
    before = rng.bit_generator.state
    never = run_policy_sweep(belief, truth, dist, 4, policies={"n": ("none", 0, 0),
                             "expensive": ("voi", 1000, 1000)}, p_unknown=.3, p_env=.3, rng=rng)
    assert rng.bit_generator.state == before
    assert not any(row["asks"] for row in never.values())
    old_rng = np.random.default_rng(99)
    reference_rng = np.random.default_rng(99)
    run_policy_sweep(belief, truth, dist, 4, policies={"never": ("none", 0, 0)},
                     p_unknown=.3, rng=old_rng)
    reference_rng.random()
    assert old_rng.bit_generator.state == reference_rng.bit_generator.state

    policies = {"v": ("voi", 2, 0), "h": ("entropy", 2, 0), "v2": ("voi", 4, 0)}
    known = run_policy_sweep(belief, truth, dist, 4, policies=policies,
                             p_unknown=.25, p_env=.2, unknown_u=.2, return_trace=True)
    unknown = run_policy_sweep(belief, truth, dist, 4, policies=policies,
                               p_unknown=.25, p_env=.21, unknown_u=.2, return_trace=True)
    for label in policies:
        left, right = known[label], unknown[label]
        assert left["ask_answer"] >= 0 and right["ask_answer"] == -1
        assert left["ask_object"] == right["ask_object"] and left["ask_visit"] == right["ask_visit"]
        assert left["ask_voi"] == right["ask_voi"] and left["ask_entropy"] == right["ask_entropy"]
        assert left["trace"][0]["action"] == right["trace"][0]["action"] == "ask"
        assert right["found_all"] and right["total_cost"] == pytest.approx(
            right["travel_meters"] + right["visits"] + policies[label][1])

    # Every triggered arm shares one random event, including different objects.
    run_policy_sweep(belief, truth, dist, 4, policies=policies, p_unknown=.3, rng=rng)
    expected = np.random.default_rng(47)
    expected.random()
    assert rng.bit_generator.state == expected.bit_generator.state

    kwargs = dict(ask_cost=2, threshold=0, p_unknown=.3, rng=43, return_trace=True)
    assert run_episode(belief, truth, dist, 4, **kwargs) == run_episode(
        belief, truth, dist, 4, p_env=.3, **kwargs)



def test_stage2_first_visit_nonowner_hit_and_miss_vs_independent():
    belief, truth, _ = _stage2_toy_belief()
    model = s2_replay.exact_product(belief)
    for target, did_hit in ((truth, True), (np.array([1, 3]), False)):
        shift = s2_replay.audit_visit(belief, target, 0, [True, True], family="mixed", query=[11, 23])
        assert shift["owner"] == 0 and shift["owner_id"] == 11 and shift["hit"] == did_hit
        assert shift["peer_ids"] == [23] and shift["peer_indices"] == [1]
        assert shift["peer_types"] == ["C->C"]
        assert shift["tv"][0] > .45 and shift["log_gain"][0] > 0
        null = s2_replay.audit_visit(model, target, 0, [True, False], family="mixed")
        assert max(null["tv"]) < 1e-12 and abs(null["log_gain"][0]) < 1e-12
    # A singleton clean target can harm log score on a cross-mode truth.
    contrary = s2_replay.audit_visit(belief, [0, 3], 0, [False, True], family="mixed")
    assert contrary["log_gain"][0] < 0 and contrary["peer_types"] == ["I->C"]


def test_stage2_validation_and_test_use_same_free_hub_and_locked_not_oracle_actions():
    b, truth, _ = _stage2_toy_belief()
    exact = s2_replay.exact_product(b)
    beliefs = {name: (exact if name in ("blind_bayesian", "clean_flow_shuffled") else b)
               for name in s2_replay.BELIEF_METHODS}
    room = np.array([0, 1, 0, 1])
    travel = np.full((5, 5), 5.25)
    travel[:4, :4] = np.where(room[:,None] == room, 3.5, 10.5)
    np.fill_diagonal(travel, 0)
    maps = {"unit_check": np.zeros_like(travel), "room_travel": travel}
    episode = dict(house=100, step=3, seed=41, family="mixed", timing="redraw", beliefs=beliefs,
                   truth=truth, coupled=[True, False], query=[15, 31])
    validation = s2_replay.validation_replay(episode, maps, .1)
    locks = {}
    for name, val in validation["methods"].items():
        locks[name] = {}
        for mode, prices in s2_replay.COSTS.items():
            assert len(s2_replay.grid_for(name, mode)) == 15
            locks[name][mode] = {}
            for plan, grid in val[mode]["grid"].items():
                assert len(grid) == 15
                assert grid[0]["asks"] == 1 and grid[0]["ask_visit"] == 0 and grid[-1]["asks"] == 0
                assert grid[0]["unknown"] == (float(plan) > .1)
                assert all(x["total_cost"] == pytest.approx(x["travel_meters"] + x["visits"]) for x in grid)
                locks[name][mode][plan] = {str(c): -1 for c in (prices if float(plan) == 0 else (6,))}

    test = s2_replay.test_replay(episode, maps, .1, locks)
    for name, val in validation["methods"].items():
        for mode, prices in s2_replay.COSTS.items():
            panel = test["methods"][name][mode]
            assert panel["no_ask"] == val[mode]["no_ask"]
            if name != s2_replay.SLATE:
                assert panel["hub"] == val[mode]["hub"]
                hub = panel["hub"]
                assert hub["object"] == val[mode]["grid"]["0.0"][0]["ask_object"]
                assert hub["free_voi"] == val[mode]["grid"]["0.0"][0]["ask_voi"]
                assert hub["realized_saving"] == pytest.approx(hub["no_ask_cost"]-hub["forced_cost"])
            for c in prices:
                assert panel["calibrated"][str(c)]["total_cost"] == pytest.approx(
                    val[mode]["grid"]["0.0"][0]["total_cost"] + c)
        for p in (.2, .4):
            shifted = test["robust"][name][f"shifted_{p}"]
            main = test["methods"][name]["room_travel"]["calibrated"]["6"]
            assert shifted["planner_p"] == 0 and shifted["env_p"] == p
            assert shifted["calibrated"]["trigger_signature"] == main["trigger_signature"]
            assert shifted["calibrated"]["unknown"] and not main["unknown"]
            matched = test["robust"][name][f"matched_{p}"]["calibrated"]
            assert matched["ask_voi"] == pytest.approx((1-p)*main["ask_voi"])
    audit = test["audit"]
    assert len(audit) == 2 * 2 * len(s2_replay.AUDIT_METHODS)
    for mode in maps:
        common = [r for r in audit if r["site_policy"] == "common" and r["mode"] == mode]
        assert len({(r["site"], r["owner"], r["hit"]) for r in common}) == 1
    assert all(max(r["tv"]) < 1e-12 for r in audit if r["method"] in ("blind_bayesian", "exact_product"))


def test_stage2_household_resampling_contrasts_and_holm():
    import numpy as np
    from latentworld import b2_stage2_statistics as stats

    def outcome(walk, visits, asks, price):
        return dict(total_cost=walk+visits+price*asks, travel_meters=walk, visits=visits, asks=asks)

    book = stats._Book()
    for house in range(6):
        family = ("independent", "linked", "mixed")[house//2]
        book.families[house] = family
        for seed in (41, 42):
            methods = {}
            for method in ("clean_flow", "clean_flow_shuffled", "clean_ar", "clean_ar_shuffled"):
                modes = {}
                for mode, prices in stats.PRICES.items():
                    # At room 6, Flow raw-cal=1, noask-cal=2+house and shuffle noask-cal=2.
                    price_rows = {str(c): outcome(10 if method=="clean_flow" else 11, 3, 0, c) for c in prices}
                    modes[mode] = dict(calibrated=price_rows,
                                       raw={str(c): outcome(5, 3, 1, c) for c in prices},
                                       no_ask=outcome(12+house if method=="clean_flow" else 13, 3, 0, 0))
                methods[method] = modes
            stats._paired_panel(book, dict(house=house, seed=seed, step=10, family=family,
                                          timing="redraw", methods=methods))
    output = book.summarize(64)
    primary = output["primary"]
    assert primary["raw_minus_calibrated"]["mean"] == 1.
    assert primary["no_ask_minus_calibrated"]["mean"] == 4.5
    assert primary["calibrated_DiD"]["mean"] == 2.5
    assert primary["calibrated_DiD"]["households"] == 6
    assert primary["calibrated_DiD"]["n"] == 12
    # Independent replication of the family-stratified draws on paired household means.
    rng = np.random.default_rng(stats.RESAMPLE_SEED)
    by_family = sorted(set(book.families.values()))
    sums = np.zeros(64)
    for f in by_family:
        h = [i for i in range(6) if book.families[i] == f]
        sums += rng.multinomial(2, [.5,.5], size=64) @ np.asarray(h, dtype=float)
    boot = sums / 6
    np.testing.assert_allclose(primary["calibrated_DiD"]["ci95"], np.quantile(boot,[.025,.975]))
    expected_p = (1+sum(abs(boot-2.5)>=2.5))/65
    assert primary["calibrated_DiD"]["p_centered"] == expected_p
    stats._holm(primary)
    assert all(p["p_holm"] >= p["p_centered"] for p in primary.values())
    example = {k: dict(p_centered=p) for k,p in zip(stats.PRIMARY,(.01,.04,.041))}
    stats._holm(example)
    np.testing.assert_allclose([example[k]["p_holm"] for k in stats.PRIMARY], [.03,.08,.08])
    assert "p_holm" not in output["panels"]["unit_check"]["2"]["clean_ar"]["calibrated_DiD"]["total_cost"]


def test_stage2_calibration_deciles_are_frozen_on_validation_and_keep_scatter_ids():
    import numpy as np
    from latentworld import b2_stage2_statistics as stats

    def row(split, house, x, saving):
        hub = dict(object=2, free_voi=x, realized_saving=saving, no_ask_cost=25., forced_cost=25.-saving)
        return dict(split=split, house=house, step=10, seed=41,
                    methods={"clean_flow": {mode: dict(hub=hub) for mode in stats.PRICES}})
    val = [row("val", i, i, i-3) for i in range(10)]
    extreme = row("test", 90, 1.e5, -6.)
    locks = stats.freeze_bin_edges(val)
    np.testing.assert_allclose(locks["clean_flow"]["room_travel"], np.arange(1,10)*.9)
    with pytest.raises(ValueError, match="val-only"):
        stats.freeze_bin_edges(val+[extreme])
    locations = stats._hub_points([extreme], "test")
    result = stats._calibration(locations, locks)["clean_flow"]["room_travel"]
    assert result["points"] == [(90, 10, 41, 1.e5, -6., 2, 25., 31.)]
    assert [cell["count"] for cell in result["bins"]] == [0]*9+[1]
    assert result["bins"][-1]["realized"] == -6.
    assert result["pearson"] is None
    val_summary = stats._calibration(stats._hub_points(val, "val"), locks)["clean_flow"]["unit_check"]
    assert val_summary["ols_slope"] == pytest.approx(1.)
    assert val_summary["ols_intercept"] == pytest.approx(-3.)
    assert val_summary["spearman"] == pytest.approx(1.)
