"""Stage 1 acceptance: aligned native sensing, soft evidence, physical querying and paired inference."""
import copy
from itertools import product as cartesian_product
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from latentworld import homer_stage1 as native
from latentworld.voi_query_planner import (
    Belief, condition, forecast_scores, independent_belief, init_belief,
    make_routes, run_episode, run_policy_sweep, score_queries,
)


def test_paired_zero_effect_and_rate_overlap(tmp_path):
    from run_homer_interactive_srf import (
        ENTROPY_GRID, METHODS, PRICES, VOI_GRID, ceilings, interpolate_rate, paired_index,
        paired_summary, rate_curve, write_artifacts,
    )
    rows = []
    for day in range(2):
        for method in METHODS:
            def result(c):
                asks = int(c != 0 and day == 0)
                travel = 10. - 3.*asks
                return dict(total_cost=travel+1+c*asks, visits=1, asks=asks, travel_meters=travel,
                            found_all=True, ask_answer=0 if asks else -1, oos_answer=False, empirical_exhausted=False,
                            **{f'found_at_{b}m':1. for b in (15,20,25,30,35)})
            grid = ENTROPY_GRID if method == 'slate_entropy' else VOI_GRID
            rows.append(dict(day=day, household='A', episode_id=day, seed=41, method=method, step=21,
                             sensor='native_closed', truth=[0], query=[1], family='general',
                             oracle_m=7., oracle_visits=1, forecast={'single_top1':.9}, no_ask=result(0),
                             paid={str(c):result(c) for c in PRICES},
                             curve=[[int(i==0), 7. if not i else 10.] for i in range(len(grid))]))
    idx = paired_index(rows, require_full=False)
    s = paired_summary(idx)
    assert s['G_nav']['ci95'] == [0.,0.]
    assert s['prices']['6']['Delta_srf']['mean'] == -1.5
    assert s['prices']['6']['DiD']['ci95'] == [0.,0.]
    assert not s['go_at_6m']
    rc = rate_curve(idx, replications=12)
    assert rc['matched_distance']['0.25']['slate_entropy']['ci95'] == [0.,0.]
    assert interpolate_rate(np.array([[.4,13],[.2,15]]),.1) is None
    assert interpolate_rate(np.array([[.4,13],[.2,15],[.4,6]]),.3) == pytest.approx(14.)
    assert ceilings(dict(native_closed=idx, transparent=idx))['native_minus_transparent']['distance_headroom_m']['mean'] == 0.
    write_artifacts(tmp_path, {}, {'native_closed': idx}, {'native_closed': {}}, {})
    outputs = {p.name for p in tmp_path.iterdir()}
    assert outputs == {'protocol.json', 'go_nogo_report.md', 'paired_summary.json',
                       'episodes.jsonl.gz', 'ceiling_and_audit.json', 'rate_curve.json'}
    assert 'No-Go' in (tmp_path/'go_nogo_report.md').read_text()
    assert json.loads((tmp_path/'rate_curve.json').read_text())['native_closed']['matched_at_srf_paid_rate']['6']
    for bad in (rows[:-1], [*rows,rows[0]]):
        with pytest.raises(ValueError):
            paired_index(bad, require_full=False)
    bad = copy.deepcopy(rows)
    bad[-1]['truth'] = [2]
    with pytest.raises(ValueError, match='Mismatched'):
        paired_index(bad, require_full=False)
    # A complete per-episode group is insufficient for a production publication.
    with pytest.raises(ValueError, match='1620'):
        paired_index(rows)


def test_runner_training_resume_and_one_physical_episode(tmp_path, monkeypatch):
    """Exercise normal training, checkpoint reload, val lock, six arms and atomic rows on CPU."""
    from run_homer_interactive_srf import (
        METHODS, PRICES, classical_models, evaluate, paired_index, parse_args, read_rows,
        train_model, tune, validation_classical, verify_or_create, write_rows,
    )
    rng = np.random.default_rng(18)
    q, k, r, t = 6, 2, 3, 21
    support = np.tile([0,1],(q,1))
    splits = {}
    for name in ('train','val','test'):
        slot = rng.integers(k,size=(1,t,q))
        splits[name] = dict(slot=slot,rec=slot.copy(),history=np.zeros((1,t,q,k,2),np.float32))
    splits['test']['rec'][0,-1,0] = 2
    splits['test']['slot'][0,-1,0] = -1
    dist = np.abs(np.subtract.outer(np.arange(r+1),np.arange(r+1))).astype(float)
    data = dict(household='A', num_objects=q, num_receptacles=r, obj_emb=rng.normal(size=(q,4)).astype('f'),
                rec_emb=rng.normal(size=(r,5)).astype('f'), floorplan=dict(dist=dist,hub_idx=r),
                object_node_ids=np.arange(q)+10, public_rec_ids=np.arange(r)+20, splits=splits,
                support=support, valid_alt=np.ones_like(support,dtype=bool), k_counts=np.full(q,k), k_max=k,
                coupled_pool=np.array([],dtype=int), nmi=np.zeros((q,q)))
    eps = [dict(day=0, step=t-1, query=np.arange(q), episode_id=0, household='A', family='general')]
    args = parse_args(['--updates','1','--window','4','--batch-size','1','--width','12',
                       '--sel-samples','8','--eval-samples','12'])
    device = torch.device('cpu')
    models = {kind:train_model(kind,tmp_path/(kind+'.pt'),data,eps,args,41,device)
              for kind in ('srf','vanilla')}
    # Interrupt the second validation, then restart from the first checkpoint.
    # Compare the optimizer's resulting weights and validation choices to an uninterrupted run.
    import run_homer_interactive_srf as runner
    resume_args = copy.copy(args)
    resume_args.updates, resume_args.validate_every = 2, 1
    reference_path, resumed_path = tmp_path/'reference.pt', tmp_path/'resumed.pt'
    train_model('srf', reference_path, data, eps, resume_args, 41, device)
    normal_validation = runner.infer_neural_episodes

    def interrupt_second_validation(*call_args):
        if resumed_path.exists():
            raise InterruptedError
        return normal_validation(*call_args)

    with monkeypatch.context() as patch:
        patch.setattr(runner, 'infer_neural_episodes', interrupt_second_validation)
        with pytest.raises(InterruptedError):
            train_model('srf', resumed_path, data, eps, resume_args, 41, device)
    train_model('srf', resumed_path, data, eps, resume_args, 41, device)
    uninterrupted, resumed = [torch.load(p, weights_only=True) for p in (reference_path, resumed_path)]
    assert uninterrupted['history'] == resumed['history']
    for key in ('current', 'best'):
        for name, value in uninterrupted[key].items():
            torch.testing.assert_close(value, resumed[key][name], rtol=0., atol=0.)
    lock = tune(data,eps,models['srf'],args,41,device)
    assert set(lock['thresholds']) == set(map(str,PRICES))
    params = validation_classical(data,eps,args)
    classical = classical_models(data,args,params['blend'],params['mi'])
    rows = list(evaluate(data,'native_closed',eps,models,classical,lock,args,41,device))
    assert {r['method'] for r in rows} == set(METHODS)
    assert len(paired_index(rows,require_full=False)) == 1
    file = tmp_path/'rows.jsonl.gz'
    write_rows(file,rows)
    assert read_rows(file) == rows
    meta = tmp_path/'cfg.json'
    verify_or_create(meta, lock)
    verify_or_create(meta, json.loads(meta.read_text()))
    with pytest.raises(RuntimeError,match='Incompatible resume'):
        verify_or_create(meta,{})


def test_exposure_hmm_bayes_four_ninths_positive_and_impossible_misses():
    from latentworld.homer_stage1 import exposure_update

    prior = np.array([.5, .5])
    np.testing.assert_allclose(exposure_update(prior, [.2, 0], [0, 0]), [4/9, 5/9])
    np.testing.assert_allclose(exposure_update(prior, [.4, 0], [0, 0], p_det=.5), [4/9, 5/9])
    np.testing.assert_array_equal(exposure_update(prior, [0, 0], [0, 0]), prior)
    np.testing.assert_array_equal(exposure_update(prior, [0, 0], [1, 0]), [1., 0.])
    np.testing.assert_array_equal(exposure_update([1, 0], [1, 0], [0, 0], fallback=prior), [0, 1])
    with pytest.raises(ValueError, match="all physical states"):
        exposure_update(prior, [1, 1], [0, 0], fallback=prior)


def test_ecrom_chow_liu_train_only_full_map_and_dock_gap():
    from latentworld.homer_stage1 import ECROMHMMFilter, Stage1ChowLiuForest

    train = np.array([[[0, 0], [1, 1], [2, 2]], [[1, 1], [0, 0], [2, 2]]])
    data = dict(splits={'train': {'rec': train, 'slot': np.where(train < 2, train, -1)}},
                support=np.array([[0, 1, 0], [0, 1, 0]]), k_counts=np.array([2, 2]),
                valid_alt=np.array([[1, 1, 0], [1, 1, 0]], dtype=bool), k_max=3, num_receptacles=3)
    query = np.array([0, 1])
    # Padded duplicates of rec0 carry bogus positive evidence.
    history = np.zeros((3, 2, 3, 2), np.float32)
    history[..., 2, :] = 1
    hmm = ECROMHMMFilter(data, clock_blind=True)
    np.testing.assert_allclose(hmm.physical_marginals(history, query, 0), 1/3)
    history[0, :, 0, 0] = .2
    np.testing.assert_allclose(hmm.marginals(history, query, 0)[:, 0], 4/9)
    history[0, :, :2, 0] = 1
    np.testing.assert_array_equal(hmm.physical_marginals(history, query, 0), [[0, 0, 1], [0, 0, 1]])
    with pytest.raises(ValueError, match="outside modeled"):
        hmm.marginals(history, query, 0)
    forest = Stage1ChowLiuForest(data, hmm, clock_blind=True)
    np.testing.assert_array_equal(forest.sample_physical(history, query, 0, samples=16,
                                                         rng=np.random.default_rng(0)), np.full((16, 2), 2))
    history[0, :, 1, 1] = 1
    np.testing.assert_array_equal(hmm.marginals(history, query, 0), [[0, 1, 0], [0, 1, 0]])
    rng = np.random.default_rng(5)
    np.testing.assert_array_equal(forest.sample(history, query, 0, samples=16, rng=rng), np.ones((16, 2)))
    blind = ECROMHMMFilter(data, clock_blind=True, dock_gap=1)
    np.testing.assert_allclose(blind.physical_marginals(history, query, 0), 1/3)
    physical = np.zeros_like(history)
    physical[0, :, 2, 1] = 1
    np.testing.assert_array_equal(hmm.physical_marginals(physical, query, 0, events_on_map=True),
                                  [[0, 0, 1], [0, 0, 1]])


def test_pair_weighted_moments_and_hazard_with_partial_alpha():
    from latentworld.homer_stage1 import _weighted_pair_moments, pair_exposure_stats

    events = torch.zeros(1, 2, 1, 3, 2)
    events[0, 0, 0, :, 0] = torch.tensor([.5, 1., .5])
    events[0, 1, 0, :, 0] = 1
    valid_alt = torch.ones(1, 2, 1, dtype=torch.bool)
    valid_steps = torch.tensor([[True, False, True]])
    stats = pair_exposure_stats(events, valid_alt, valid_steps, hazard=.2)
    torch.testing.assert_close(stats.weights[0, 0, 1], torch.tensor([.5, 0., .5]))
    assert stats.overlap[0, 0, 1].item() == pytest.approx(1.)
    assert stats.n_eff[0, 0, 1].item() == pytest.approx(.8)
    assert stats.has_ov[0, 0, 1].item() == pytest.approx(.75)
    assert stats.multi[0, 0, 1].item() == pytest.approx(.25)
    # A real missing clock step applies hazard decay, unlike padding.
    events[:, :, :, 1] = 0
    valid_steps[:] = True
    spaced = pair_exposure_stats(events, valid_alt, valid_steps, hazard=.2)
    assert spaced.n_eff[0, 0, 1].item() == pytest.approx(.84)
    frame = torch.tensor([[[[[2.], [100.], [4.]]], [[[1.], [100.], [-1.]]]]])
    tensors = _weighted_pair_moments(frame, stats)
    for array, expected in zip(tensors, [-1., 10., 0., 1.]):
        assert array[0, 0, 1].item() == pytest.approx(expected)

    events.zero_()
    events[..., 0] = 1e-4
    rare = pair_exposure_stats(events, valid_alt, valid_steps, hazard=.2)
    assert rare.has_ov[0, 0, 1].item() == pytest.approx(3e-8, abs=1e-14)
    assert rare.multi[0, 0, 1].item() == pytest.approx(3e-16, abs=1e-21)

    events.zero_()
    events[:, 0, :, 0, 1] = 1
    events[:, 1, :, 0, 0] = .2
    partial = pair_exposure_stats(events, valid_alt, valid_steps, hazard=.2)
    assert partial.overlap[0, 0, 1].item() == pytest.approx(.2)
    assert _weighted_pair_moments(frame, partial)[0][0, 0, 1].item() == pytest.approx(2.)


def test_stage1_binary_equivalence_and_finite_training_gradients():
    from latentworld.blind_routine_flow import _blind_effective_overlap
    from latentworld.homer_closed_loop import HomerSelectiveForecaster, homer_srf_objective
    from latentworld.homer_stage1 import Stage1SelectiveForecaster, pair_exposure_stats
    from test_homer_closed_loop import _dummy_variable_k_batch

    torch.manual_seed(42)
    batch, _ = _dummy_variable_k_batch(batch_size=1)
    events = batch['events']
    events[..., 0] = (torch.rand(events[..., 0].shape) > .85).float()
    events[..., 1] = events[..., 0] * (torch.rand(events[..., 0].shape) > .9)
    events *= batch['valid_alt'][..., None, None]
    mask = events[..., 0].amax(2)
    stats = pair_exposure_stats(events, batch['valid_alt'], batch['valid_steps'], hazard=.2)
    torch.testing.assert_close(stats.n_eff, _blind_effective_overlap(mask, .2))
    torch.testing.assert_close(stats.has_ov, (stats.overlap > 0).float())
    torch.testing.assert_close(stats.multi, (stats.overlap > 1).float())
    original = HomerSelectiveForecaster(12, 9, 32, 40, width=16, k=4)
    model = Stage1SelectiveForecaster(12, 9, 32, 40, width=16, k=4)
    model.load_state_dict(original.state_dict())
    for a, b in zip(original.condition_from_batch(batch), model.condition_from_batch(batch)):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=2e-6)
    events[..., 0] *= .35
    condition = model.condition_from_batch(batch)
    loss = homer_srf_objective(model, condition, batch['targets'], 'flow')
    loss.backward()
    assert model.logit_hazard.grad is not None
    assert torch.isfinite(loss) and all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())



def test_aligned_closed_fridge_counts_and_compact_cache(tmp_path, monkeypatch):
    root = Path(os.environ.get("HOMER_ROOT", "/gpfs/work/cpt/jiachenhou23/datasets/HOMER_PLUS"))
    house = root / "HouseholdA"
    if not house.is_dir():
        pytest.skip("Requires public HOMER+ HouseholdA (set HOMER_ROOT)")
    processed = house / "processed_seqLM_coarse"
    layout = native.NativeLayout.from_common(json.loads((processed / "common_data.json").read_bytes()))
    fridge = layout.rec_ids.index(1006)
    counts = []
    for day in range(3):
        stem = f"{day:03}"
        raw_path = house / "routines_train" / f"{stem}.json"
        pt_path = processed / "train" / f"{stem}.pt"
        aligned = native.read_native_day(raw_path, pt_path, layout, cache_dir=tmp_path)
        assert aligned["raw_frame"].shape == (109,)
        np.testing.assert_array_equal(aligned["times"], np.arange(360, 1441, 10))
        counts.append(aligned["closed_direct_counts"][fridge])
        at_closed_fridge = ((aligned["parent_rec"] == fridge) &
                            (aligned["door"][:, fridge, None] == native.CLOSED))
        np.testing.assert_array_equal(counts[-1], [
            np.count_nonzero(at_closed_fridge & (aligned["placement"] == code))
            for code in (native.INSIDE, native.ON)])
    np.testing.assert_array_equal(counts, [[495, 40], [500, 40], [494, 45]])
    np.testing.assert_array_equal(np.sum(counts, axis=0), [1489, 125])
    assert len(list(tmp_path.glob("day-*.npz"))) == 3

    def unexpected_parse(*args):
        raise AssertionError("Cache hit attempted to re-parse a raw day")

    monkeypatch.setattr(native, "_native_day", unexpected_parse)
    cached = native.read_native_day(raw_path, pt_path, layout, cache_dir=tmp_path)
    np.testing.assert_array_equal(cached["placement"], aligned["placement"])
    np.testing.assert_array_equal(cached["door"], aligned["door"])


def test_grid_equal_time_and_latest_past_only():
    frames = native._grid_frames([360, 369.1, 370, 370, 379.9, 380.1], [360, 370, 380, 390])
    np.testing.assert_array_equal(frames, [0, 3, 4, 5])
    with pytest.raises(ValueError):
        native._grid_frames([361], [360])


def test_closed_surface_counterfactual_keeps_calibrated_miss():
    door = native.door_state({"properties": ["CAN_OPEN"], "states": ["CLOSED"]})
    counter = native.door_state({"properties": ["SURFACES"], "states": ["CLOSED"]})
    open_door = native.door_state({"properties": ["CAN_OPEN"], "states": ["OPEN"]})
    assert (door, counter, open_door) == (native.CLOSED, native.EXPOSED, native.EXPOSED)
    doors = np.array([[[door, counter], [door, counter], [open_door, counter]]])
    support = np.array([[0, 1], [0, 1]])
    args = dict(support=support, valid_alt=np.ones_like(support, bool))
    rec = np.array([[[0, 0], [0, 1], [0, 0]]])
    rel = np.array([[[native.ON, native.INSIDE], [native.INSIDE, native.ON], [native.INSIDE, native.INSIDE]]])
    world = dict(door=doors, placement=rel, parent_rec=rec)
    visits = np.ones_like(doors, dtype=bool)
    prior = np.array([[.25, 1.], [0., 1.]])
    stream = native.make_patrol_events(world, visits, prior, **args)
    np.testing.assert_array_equal(stream[0, 0, 0, 0], [.25, 1])
    np.testing.assert_array_equal(stream[0, 1, 0, 0], [.25, 0])
    np.testing.assert_array_equal(stream[0, 0, 1, 0], [0., 0])
    np.testing.assert_array_equal(stream[0, 1, 1, 1], [1., 1])
    np.testing.assert_array_equal(stream[0, 2, :, 0], [[1., 1.], [1., 1.]])
    # A real ON placement with zero train likelihood is still visible (surprise hit).
    rel[0, 0, 1] = native.ON
    other = native.make_patrol_events(world, visits, prior, **args)
    np.testing.assert_array_equal(other[..., 0], stream[..., 0])
    np.testing.assert_array_equal(other[0, 0, 1, 0], [0., 1])
    visits[0, 0, :] = False
    transparent = native.make_patrol_events(world, visits, prior, sensor="transparent", **args)
    np.testing.assert_array_equal(transparent[0, 0], 0)
    np.testing.assert_array_equal(transparent[0, 1, 0, 0], [1., 1.])


def test_train_only_fits_public_geometry_and_physical_oos(tmp_path):
    house = tmp_path / "Tiny"
    proc = house / "processed_seqLM_coarse"
    ids = [1, 2, 3, 4, 5]
    classes = ["bathroom", "cupboard", "bathroom_counter", "fridge", "mug"]
    categories = ["Rooms", "Furniture", "Furniture", "Furniture", "Props"]
    common = dict(node_ids=ids, node_classes=classes, node_categories=categories,
                  static_nodes=ids[:4], start_time=360, end_time=380, dt=10)
    for part in ("train", "test"):
        (proc / part).mkdir(parents=True)
        (house / f"routines_{part}").mkdir()
    (proc / "common_data.json").write_text(json.dumps(common))
    torch.save(dict(objects=torch.eye(5)), proc / "common_embedding_map.pt")

    def write_day(part, i, locations):
        nodes = [dict(id=n, class_name=cls, category=cat,
                      properties=["CAN_OPEN"] if n in (2, 4) else [],
                      states=["CLOSED"] if n in (2, 3, 4) else [])
                 for n, cls, cat in zip(ids, classes, categories)]
        graphs = []
        edges = torch.zeros((3, 5, 5))
        times = [360, 370, 380]
        for t, rec_id in enumerate(locations):
            edges[t, :4, 0] = 1
            edges[t, 4, rec_id - 1] = 1
            graphs.append(dict(nodes=nodes, edges=[dict(from_id=5, to_id=rec_id,
                               relation_type="ON" if rec_id == 3 else "INSIDE")]))
        name = f"{i:03}"
        (house / f"routines_{part}" / f"{name}.json").write_text(json.dumps(dict(graphs=graphs, times=times)))
        torch.save(dict(edges=edges, node_ids=ids, times=times), proc / part / f"{name}.pt")

    write_day("train", 0, [2, 2, 3])
    write_day("train", 1, [4, 4, 4])
    write_day("test", 0, [4, 4, 4])
    args = dict(train_days=1, cache_dir=tmp_path / "cache")
    a = native.load_stage1_household(tmp_path, "Tiny", **args)
    assert a["public_rec_ids"].tolist() == ids[:4]
    np.testing.assert_array_equal(a["p_ext"][0, 1:3], [0., 1.])
    # Unobserved fridge remains a physically reachable site on the public map.
    assert np.isfinite(a["floorplan"]["dist"]).all()
    np.testing.assert_array_equal(a["splits"]["test"]["rec"], 3)
    np.testing.assert_array_equal(a["splits"]["test"]["slot"], -1)
    write_day("train", 1, [3, 2, 3])
    write_day("test", 0, [1, 2, 1])
    b = native.load_stage1_household(tmp_path, "Tiny", **args)
    assert a["audit"]["train_key"] == b["audit"]["train_key"]
    assert a["fingerprint"] != b["fingerprint"]
    for key in ("support", "p_ext", "public_rec_ids", "nmi", "train_step_activity"):
        np.testing.assert_array_equal(a[key], b[key])
    for key in ("history", "visits"):
        np.testing.assert_array_equal(a["splits"]["train"][key], b["splits"]["train"][key])
    transparent = native.load_stage1_household(tmp_path, "Tiny", sensor="transparent", **args)
    for split in ("train", "val", "test"):
        np.testing.assert_array_equal(b["splits"][split]["visits"], transparent["splits"][split]["visits"])
def _voi_worlds(belief):
    """Tiny exhaustive reference, independent of the route-prefix implementation."""
    q, r = belief.product.shape
    worlds = np.asarray(list(cartesian_product(range(r), repeat=q)))
    mass = belief.fallback_weight * belief.product[np.arange(q), worlds].prod(axis=1)
    for state, weight in zip(belief.states, belief.weights):
        mass[(worlds == state).all(axis=1)] += belief.empirical_weight * weight
    return worlds, mass


def test_stage1_exact_conditioning_of_empty_draw_bin_and_impossible_history():
    slots = np.array([[0, 1], [0, 1]])
    b = init_belief(slots, slots * 0 + [0, 1], np.ones_like(slots), 3,
                    epsilon=0.06, beta=1.0)
    # Visit site 0, find neither item. Every empirical particle contradicts this observation.
    miss = np.ones((2, 3))
    miss[:, 0] = 0
    probability, after = condition(b, miss)
    assert probability == pytest.approx(b.fallback_weight * np.prod(b.product[:, 1:].sum(axis=1)))
    assert after.empirical_weight == 0
    assert not after.marginals()[:, 0].any()
    assert after.marginals()[:, 2].min() > 0

    # A later out-of-slot answer restricts one row and preserves the earlier visit.
    answer = np.ones((2, 3))
    answer[0] = [0, 0, 1]
    prob, next_b = condition(after, answer)
    assert prob == pytest.approx(after.marginals()[0, 2])
    np.testing.assert_allclose(next_b.marginals()[0], [0, 0, 1])
    assert next_b.marginals()[1, 0] == 0
    assert next_b.marginals()[1, 2] > 0
    impossible = np.ones((2, 3))
    impossible[0] = [1, 0, 0]
    assert condition(next_b, impossible) == (0.0, None)

    # The floor must survive histories where the empirical weight rounds to 1.0.
    tiny = init_belief(slots, slots * 0 + [0, 1], np.ones_like(slots), 3, epsilon=1e-20)
    assert tiny.empirical_weight == 1.0
    assert condition(tiny, miss)[0] > 0


def test_stage1_shared_visit_confirms_both_objects_and_one_paid_query_only():
    slots = np.array([[0, 1], [0, 1]])
    b = init_belief(np.array([[0, 0], [1, 1]]), slots, slots >= 0, 3, epsilon=0.02)
    # All public locations are equally far from the hub and one another.
    dist = np.ones((4, 4)) - np.eye(4)
    rows = run_policy_sweep(b, [2, 2], dist, 3, inspect_cost=0.5, rng=23, return_trace=True,
                            policies={"ask": ("entropy", 4.0, -1.0),
                                      "no": ("none", 4.0, 0), "expensive": ("voi", 1000, 1000)})
    ask = rows["ask"]
    assert ask["asks"] == 1 and ask["oos_answer"] and ask["empirical_exhausted"]
    assert ask["ask_answer"] == 2
    assert ask["trace"][0]["action"] == "ask"
    assert ask["trace"][0]["found"] == [False, False]
    assert ask["trace"][0]["pos"] == 3 and ask["trace"][0]["travel_meters"] == 0
    assert ask["trace"][0]["visits"] == 0
    assert ask["trace"][-1]["action"] == "visit"
    assert ask["trace"][-1]["pos"] == 2 and ask["trace"][-1]["found"] == [True, True]
    assert ask["found_all"] and ask["visits"] >= 1
    assert ask["total_cost"] == pytest.approx(ask["travel_meters"] + 0.5 * ask["visits"] + 4.0)
    assert rows["expensive"] == rows["no"]
    separate = run_episode(b, [2, 2], dist, 3, query_rule="entropy", ask_cost=4, threshold=-1,
                           inspect_cost=0.5, rng=23, return_trace=True)
    assert separate == ask
    with pytest.raises(ValueError, match="one question"):
        run_episode(b, [2, 2], dist, 3, ask_budget=2)


def test_stage1_swap_has_zero_free_route_value_and_informative_entropy():
    sites = np.array([[0, 1], [1, 0]])
    # The two swap configurations BOTH require visiting both sites. Positive
    # product smoothing adds colocations; those worlds legitimately give small value.
    b = Belief(sites, np.array([0.5, 0.5]), 1.0, np.full((2, 2), 0.5), sites >= 0)
    dist = np.ones((3, 3)) - np.eye(3)
    routes = make_routes(b, 2, [True, True], [False, False], dist)
    scores = score_queries(b, routes, 2, [True, True], dist)
    assert len(routes) == 2
    np.testing.assert_allclose(scores.voi, 0.0, atol=1e-14)
    np.testing.assert_allclose(scores.entropy_gain, np.log(2))
    assert scores.baseline_cost == 4.0
    support = np.broadcast_to([0, 1], (2, 2))
    smoothed = init_belief(sites, support, support >= 0, 2, epsilon=0.02)
    np.testing.assert_allclose(score_queries(smoothed, routes, 2, [True, True], dist).voi, 0.01)


def test_stage1_shared_route_mc_voi_matches_enumeration_unknown_and_forecast_scores():
    draws = np.array([[1, 0], [1, 1], [0, 1], [1, 1], [1, 1]])
    support = np.array([[0, 2], [1, 0]])
    b = init_belief(draws, support, support >= 0, 3, epsilon=0.08, beta=0.5)
    coords = np.array([0.0, 1.0, 11.0, 5.0])
    dist = np.abs(coords[:, None] - coords[None, :])
    fees = np.array([1.0, 0.5, 2.0])
    unknown = np.ones(2, dtype=bool)
    routes = make_routes(b, 3, unknown, [False] * 3, dist, fees)
    scores = score_queries(b, routes, 3, unknown, dist, fees)
    worlds, probabilities = _voi_worlds(b)
    costs = np.zeros((len(worlds), len(routes)))
    for w, world in enumerate(worlds):
        for i, route in enumerate(routes):
            pos = 3
            for k, site in enumerate(route):
                costs[w, i] += dist[pos, site] + fees[site]
                pos = site
                if np.isin(world, route[:k+1]).all():
                    break
    no_query = (probabilities @ costs).min()
    expected_gains = []
    for j in range(2):
        ignored = 0.0
        informed = 0.0
        for site in range(3):
            mask = worlds[:, j] == site
            by_route = probabilities[mask] @ costs[mask]
            informed += by_route.min()
            ignored += by_route[scores.best_route]
        assert ignored == pytest.approx(no_query)
        expected_gains.append(no_query - informed)
    assert scores.baseline_cost == pytest.approx(no_query)
    np.testing.assert_allclose(scores.voi, expected_gains)
    assert np.all(scores.voi >= 0) and scores.voi.max() > 0
    for p in (0.35, 1.0):
        incomplete = score_queries(b, routes, 3, unknown, dist, fees, p_unknown=p)
        np.testing.assert_allclose(incomplete.voi, (1-p)*scores.voi)
        np.testing.assert_allclose(incomplete.entropy_gain, (1-p)*scores.entropy_gain)
    truth = np.array([0, 2])
    metrics = forecast_scores(b, truth)
    correct = (worlds == truth).all(axis=1)
    assert metrics["joint_nll"] == pytest.approx(-np.log(probabilities[correct].item()))
    assert metrics["joint_brier"] == pytest.approx(np.square(probabilities - correct).sum())


def test_stage1_smoothing_preserves_paired_column_marginals_and_independent_entropy():
    draws = np.array([[0, 1]] * 4 + [[1, 0]] * 4)
    shuffled = draws.copy()
    shuffled[:, 1] = np.roll(shuffled[:, 1], 2)
    support = np.array([[0, 1], [1, 0]])
    original, control = [init_belief(d, support, support >= 0, 3, epsilon=0.2)
                         for d in (draws, shuffled)]
    np.testing.assert_array_equal(original.marginals(), control.marginals())
    assert len(control.states) > len(original.states)
    full = np.tile(np.arange(3), (2, 1))
    indep = independent_belief(original.marginals(), full, full >= 0, 3, floor=0)
    np.testing.assert_allclose(indep.marginals(), original.marginals())
    dist = np.ones((4, 4)) - np.eye(4)
    routes = make_routes(indep, 3, [1, 1], [0, 0, 0], dist)
    scores = score_queries(indep, routes, 3, [1, 1], dist)
    p = indep.marginals()
    np.testing.assert_allclose(scores.entropy_gain, -(p*np.log(p)).sum(axis=1)/2)


def test_stage1_sensor_calibration_enters_both_neural_encoders_once():
    from test_homer_closed_loop import _dummy_variable_k_batch

    batch, _ = _dummy_variable_k_batch(batch_size=1)
    batch['events'][..., 0] = .4
    effective = dict(batch, events=batch['events'].clone())
    effective['events'][..., 0] = .2
    for cls in (native.Stage1SelectiveForecaster, native.Stage1VanillaForecaster):
        calibrated = cls(12, 9, 32, 40, width=16, p_det=.5)
        reference = cls(12, 9, 32, 40, width=16)
        reference.load_state_dict(calibrated.state_dict())
        for left, right in zip(calibrated.condition_from_batch(batch), reference.condition_from_batch(effective)):
            torch.testing.assert_close(left, right)
    assert torch.all(batch['events'][..., 0] == .4)


def test_runner_gpu_lock_precedes_output_creation(tmp_path, monkeypatch):
    from run_homer_interactive_srf import main

    monkeypatch.delenv('SLURM_JOB_ID', raising=False)
    with pytest.raises(RuntimeError, match='Slurm GPU'):
        main(['--run', str(tmp_path/'unallocated')])
    assert not (tmp_path/'unallocated').exists()


def test_confidence_interval_clusters_seeds_and_episodes_within_thirty_days():
    from run_homer_interactive_srf import HOUSEHOLDS, SEEDS, day_ci, day_means

    paired = {}
    for h, hh in enumerate(HOUSEHOLDS):
        for d in range(10):
            for ep in range(18):
                for seed in SEEDS:
                    paired[hh, d, ep, seed] = 10*h + d + (seed-42)
    ci = day_ci(day_means(paired, float))
    assert ci['n_days'] == 30 and ci['mean'] == pytest.approx(14.5)
    half = 2.045230 * np.std(np.arange(30.), ddof=1) / np.sqrt(30)
    assert ci['ci95'] == pytest.approx([14.5-half, 14.5+half])


def test_unknown_placement_draw_is_shared_across_a_contiguous_stay():
    # Known raw edges can punctuate missing ones without moving the object.
    # They determine visibility at those frames, without rerolling the latent missing placement.
    world = dict(parent_rec=np.zeros((1, 5, 1), int), door=np.full((1, 5, 1), native.CLOSED),
                 placement=np.array([0, native.ON, 0, native.INSIDE, 0]).reshape(1, 5, 1))
    kwargs = dict(support=np.array([[0]]), valid_alt=np.array([[True]]))
    for seed in range(8):
        stream = native.make_patrol_events(world, np.ones((1, 5, 1), bool), np.array([[.5]]),
                                           rng_key=seed, **kwargs)
        seen = stream[0, :, 0, 0, 1]
        assert seen[0] == seen[2] == seen[4]
        assert (seen[1], seen[3]) == (1, 0)
