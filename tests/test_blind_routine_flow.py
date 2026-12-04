import numpy as np
import pytest
import torch

from latentworld import blind_routine_flow as blind
from latentworld.complex_flow import pair_objects_k, sample_pairs_k
from latentworld.complex_graphical import OnlineChowLiuForest
from latentworld.complex_routines import complex_training_marginals
from test_complex_v3_flow import _make_v3_batch


def test_loader_reads_only_allowed_public_fields_and_prefix(monkeypatch):
    history = np.arange(4 * 3 * 2 * 2).reshape(4, 3, 2, 2)

    class Public(dict):
        def __getitem__(self, key):
            assert key in ('support', 'queries', 'history')
            return super().__getitem__(key)

    house = Public(history=history, support=np.arange(6).reshape(3, 2), queries=np.array([[2, 0]] * 4))
    monkeypatch.setattr(blind, 'public_house', lambda _: house)
    batch = blind.public_batch_blind([('a', 1), ('a', 3)], 4)
    assert set(batch) == {'seq_events', 'seq_valid', 'support', 'query'}
    np.testing.assert_array_equal(batch['seq_events'][0, :, :, :2], history[:2].transpose(1, 2, 0, 3))
    assert not batch['seq_events'][0, :, :, 2:].any()
    assert batch['seq_valid'].tolist() == [[1, 1, 0, 0], [1, 1, 1, 1]]
    assert batch['query'].tolist() == [[2, 0], [2, 0]]


def test_blind_training_refs_cover_timeline_without_reset_schedule():
    from run_bridge_b_blind_reset import blind_training_refs

    files = list(range(30))
    cfg = dict(steps=60, batch_size=6000)
    refs = blind_training_refs(files, cfg, 41, 1)
    assert refs == blind_training_refs(files, cfg, 41, 1)
    panel = {house for house, _ in refs}
    assert [sum(h % 3 == family for h in panel) for family in range(3)] == [2, 2, 2]
    counts = np.bincount([t for _, t in refs], minlength=60)
    assert len(counts) == 60 and np.all((counts > 60) & (counts < 140))


def test_blind_baselines_match_no_flag_filter_and_ignore_future():
    rng = np.random.default_rng(6)
    history = np.zeros((6, 4, 3, 2), dtype='f')
    history[..., 0] = 1
    for t in range(6):
        history[t, np.arange(4), rng.integers(3, size=4), 1] = 1
    query = [3, 1]
    expected = complex_training_marginals(history, np.zeros(6, bool), .28)
    np.testing.assert_array_equal(blind.blind_bayesian_marginals(history, .28), expected)
    now = history[:4].copy()
    history[4:] = 7
    forest = blind.BlindChowLiuForest()
    a, state = forest.sample(history, query, 3, samples=12, rng=np.random.default_rng(8))
    baseline = OnlineChowLiuForest(redraw=.28, alpha=.15, beta=1.5, mi_thresh=.05, use_partial=False)
    b, oracle = baseline.sample(now, np.zeros(4, bool), query, 3, samples=12, rng=np.random.default_rng(8))
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(state['mi'], oracle['mi'])
    for data in (history, now):
        draws = blind.sample_blind_bayesian(data, query, 3, .28, 12, np.random.default_rng(8))
        assert draws.shape == (12, 2)
        np.testing.assert_array_equal(draws, blind.sample_independent_marginals(
            expected[3, query], 12, np.random.default_rng(8)))


def test_effective_overlap_value_and_hazard_derivative():
    inspected = torch.tensor([[[1, 1, 0, 1], [1, 1, 0, 1], [0, 0, 0, 0]]]).float()
    hazard = torch.tensor(.25, requires_grad=True)
    overlap = blind._blind_effective_overlap(inspected, hazard)
    assert overlap[0, 0, 2].item() == 0
    value = overlap[0, 0, 1]
    assert value.item() == pytest.approx(1 + .25 + 1 - .75**2)
    value.backward()
    assert hazard.grad.item() == pytest.approx(1 + 2 * .75)


@pytest.mark.parametrize('alg', ['ar', 'flow'])
def test_clean_condition_objective_and_sampling(alg):
    torch.manual_seed(41)
    model = blind.CleanSelectiveForecaster(12, 12, node_dim=6)
    objects, sites, ev, _, valid, sup, query, _ = _make_v3_batch()

    def condition(events, support, query):
        return model.condition(model.encode(objects, sites, events, valid, support), query)

    cond = condition(ev, sup, query)
    assert torch.count_nonzero(cond[2]) == 0
    assert model.edge_gate_net[0].in_features == 6 and model.pre_gate_net[0].in_features == 5
    assert not hasattr(model, 'bp_damp')
    future = torch.where(valid[:, None, None, :, None].bool(), ev, 1 - ev)
    for a, b in zip(condition(future, sup, query), cond):
        torch.testing.assert_close(a, b, atol=0, rtol=0)

    order = torch.tensor([[1, 4, 2, 0, 5, 3], [0, 4, 2, 5, 1, 3]])
    for a, b in zip(condition(ev, sup, order), pair_objects_k(cond, order)):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
    perm = torch.tensor([1, 3, 0, 2])
    ep, sp = ev.clone(), sup.clone()
    ep[:, 0], sp[:, 0] = ev[:, 0, perm], sup[:, 0, perm]
    alt_cond = condition(ep, sp, query)
    torch.testing.assert_close(alt_cond[0][:, 0], cond[0][:, 0, perm])
    torch.testing.assert_close(alt_cond[4], cond[4])
    torch.testing.assert_close(cond[4], cond[4].transpose(1, 2))
    assert not cond[4].diagonal(dim1=1, dim2=2).any()
    empty = condition(torch.zeros_like(ev), sup, query)
    assert not empty[3].any()

    y = torch.randint(4, (2, 6))
    rng = torch.get_rng_state()
    base = blind.clean_pair_objective(model, cond, y, alg, gate_l1=0)
    torch.set_rng_state(rng)
    loss = blind.clean_pair_objective(model, cond, y, alg)
    off = ~torch.eye(6, dtype=torch.bool)
    torch.testing.assert_close(loss - base, .02 * cond[4][:, off].mean())
    loss.backward()
    for param in (model.logit_hazard, model.episodic.obs_gru.weight_ih_l0, model.edge_gate_net[0].weight,
                  model.pre_gate_net[0].weight, model.hop2_gate[0].weight):
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0
    samples = sample_pairs_k(model, cond, 7, alg, generator=torch.Generator().manual_seed(99))
    assert samples.shape == (2, 7, 6) and samples.min() >= 0 and samples.max() < 4


@pytest.mark.parametrize('alg', ('flow', 'ar'))
def test_blind_vanilla_forecaster_and_sampling(alg):
    from latentworld import blind_routine_flow as blind
    from latentworld.complex_flow import sample_k

    torch.manual_seed(17)
    model = blind.BlindVanillaForecaster(width=16, history=12, k=4, node_dim=8)
    objs = torch.randn(2, 8, 8)
    furn = torch.randn(2, 16, 8)
    ev = torch.randint(0, 2, (2, 8, 4, 12, 2)).float()
    ev[..., 1] *= ev[..., 0]
    valid = torch.tensor([[1] * 7 + [0] * 5, [1] * 12], dtype=torch.bool)
    sup = torch.randint(0, 16, (2, 8, 4))
    query = torch.tensor([[0, 1, 2, 3, 4, 5], [2, 3, 4, 5, 6, 7]])
    lat = model.encode(objs, furn, ev, valid, sup)
    cond = model.condition(lat, query)
    assert len(cond) == 3 and not cond[2].any()
    y = torch.randint(4, (2, 6))
    loss = blind.blind_vanilla_objective(model, cond, y, alg)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.episodic.obs_gru.weight_ih_l0.grad.abs().sum() > 0
    s1 = sample_k(model, cond, 9, alg, generator=torch.Generator().manual_seed(123))
    s2 = sample_k(model, cond, 9, alg, generator=torch.Generator().manual_seed(123))
    assert s1.shape == (2, 9, 6) and s1.min() >= 0 and s1.max() < 4
    np.testing.assert_array_equal(s1, s2)


def test_reports_use_household_pairs_and_first_miss_subsets(tmp_path):
    import run_bridge_a_active_search as bridge_a
    import run_bridge_b_blind_reset as bridge_b
    from latentworld.common import read_json

    for runner in (bridge_a, bridge_b):
        rows = []
        for model in (*runner.MODELS, *(m + '_shuffled' for m in runner.MODELS), *runner.BASELINES):
            for family in ('linked', 'mixed', 'independent'):
                for house in (0, 1):
                    for step, timing in enumerate(('redraw', 'ordinary')):
                        for seed in (41, 42, 43):
                            ep = dict(checks=7. + house, first_hit=bool(house), post_check1_other_l1_shift=.3,
                                      found_at_6=0., found_at_8=1., found_at_10=1., found_at_12=1.)
                            if family == 'mixed':
                                ep['mixed_first_check_coupled'] = bool(house)
                            r = dict(cell=family + '_' + timing, house=2 * ('linked', 'mixed', 'independent').index(family) + house,
                                     method=model, seed=seed, step=step, joint_brier=.5, joint_nll=2., hit_at_4=.75,
                                     search={p: ep for p in runner.POLICIES})
                            if family == 'mixed' and model in (*runner.MODELS, runner.BASELINES[0]):
                                scores = ({'g_ij': [.1, .9], '|g*R|': [.8, .2]} if model in runner.MODELS
                                          else {'MI': [.2, .8]})
                                r.update(edge_labels=[0, 1], edge_scores=scores)
                            rows.append(r)
        lock = dict(kappa_0=8., kappa_source='unit fixture')
        runner.report(tmp_path, rows, lock)
    a = read_json(tmp_path / 'bridge_a_summary.json')
    assert all(ci['houses'] == 6 and ci['lower'] == ci['upper'] == 0 for ci in a['paired_ci95'])
    assert a['overall']['v4_flow']['active']['mixed_first_check_coupled_pct'] == 50
    b = read_json(tmp_path / 'bridge_b_summary.json')
    for model in bridge_b.MODELS:
        assert b['mixed_edges'][f'{model} (g_ij)'] == dict(AUROC=1., AUPRC=1.)
        assert b['mixed_edges'][f'{model} (|g*R|)']['AUROC'] == 0.
    assert b['mixed_edges']['blind_chow_liu (MI)']['AUROC'] == 1.
    assert len(b['independent_ordinary_transfer']) == 4
    assert all(r['houses'] == 2 and r['delta'] == 0 for r in b['independent_ordinary_transfer'])
    assert all(d['episodes'] == 6 and d['misses'] == 3 and d['checks'] == 7 for d in b['first_miss'])
    assert b['forecasting']['blind_chow_liu']['overall']['ordinary_brier'] == .5
    assert (tmp_path / 'bridge_b_blind_changepoint_report.md').is_file()


def test_resume_preserves_best_snapshot_and_rng(tmp_path, monkeypatch):
    """Exercise interruption and restart with a scalar CPU objective and synthetic labels."""
    from types import SimpleNamespace
    import run_bridge_b_blind_reset as runner
    from latentworld.common import read_json
    from latentworld.medium_data import load_pt

    args = SimpleNamespace(run=tmp_path, dataset=None, v2_run=tmp_path)
    cfg = dict(lr=.01, updates=3, validate_every=1)
    steps = []
    interrupted = True
    random_values = []

    def training_refs(train, cfg, seed, step):
        nonlocal interrupted
        steps.append(step)
        if step == 2 and interrupted:
            interrupted = False
            raise InterruptedError
        return [(None, step)]

    def model(*args):
        result = torch.nn.Module()
        result.logit_hazard = torch.nn.Parameter(torch.tensor(0.))
        return result

    def objective(m, cond, truth, alg):
        draw = torch.rand(())
        random_values.append(draw.item())
        return (m.logit_hazard - draw).square()

    monkeypatch.setattr(runner, 'make_model', model)
    monkeypatch.setattr(runner, 'households', lambda *args: [])
    monkeypatch.setattr(runner, 'evaluations', lambda *args: [])
    monkeypatch.setattr(runner, 'blind_training_refs', training_refs)
    monkeypatch.setattr(runner, 'condition_blind', lambda *args: None)
    monkeypatch.setattr(runner, 'answer', lambda *args: np.array([0]))
    monkeypatch.setattr(runner, 'clean_pair_objective', objective)
    monkeypatch.setattr(runner, 'validation_brier', lambda *args: float(steps[-1]))
    monkeypatch.setattr(torch.cuda, 'get_rng_state', lambda device: torch.empty(0, dtype=torch.uint8))
    monkeypatch.setattr(torch.cuda, 'set_rng_state', lambda state, device: None)
    with pytest.raises(InterruptedError):
        runner.fit(args, cfg, torch.device('cpu'), 41, 'clean_ar')
    folder = tmp_path / '41'
    best = folder / 'clean_ar.pt'
    saved = best.read_bytes()
    runner.fit(args, cfg, torch.device('cpu'), 41, 'clean_ar')
    runner.fit(args, cfg, torch.device('cpu'), 41, 'clean_ar')
    assert best.read_bytes() == saved
    assert load_pt(folder / 'clean_ar_last.pt')['step'] == 3
    assert read_json(folder / 'clean_ar_fit.json')['selected'] == 1
    assert steps == [1, 2, 2, 3]
    np.testing.assert_array_equal(random_values, torch.rand(3, generator=torch.Generator().manual_seed(41)))
