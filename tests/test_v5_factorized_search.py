"""Small exact probability spaces for the V5 search and evidence contracts."""
from itertools import product

import numpy as np
import pytest

from latentworld.v5_factorized_search import (
    DecisionExample, candidate_partitions, chow_liu_tree, decision_aligned_selector,
    exposure_mi_scores, exposure_mi_spectral, fit_selector_weights, gate_threshold_cc,
    public_coexposure_counts, random_size_matched,
    FactorBlock, FactorizedBelief, project_belief,
    make_revisitable_routes, prefix_completion_probs, route_expected_costs,
    run_revisitable_episode, shared_library_voi,
)
from latentworld.voi_query_planner import Belief, make_routes, run_episode, score_queries


def assert_close(actual, expected, *, atol=5e-13):
    np.testing.assert_allclose(actual, expected, rtol=0., atol=atol)


def approx(value):
    return pytest.approx(value, rel=0., abs=5e-13)


def configurations(q, k):
    return np.array(list(product(range(k), repeat=q)), dtype=int)


def partitions(objects):
    """All unlabelled partitions, in the insertion order of their first object."""
    if not objects:
        yield ()
        return
    *previous, last = objects
    for blocks in partitions(previous):
        yield (*blocks, (last,))
        for i, group in enumerate(blocks):
            yield (*blocks[:i], (*group, last), *blocks[i + 1:])


def legacy_distribution(q, k):
    worlds = configurations(q, k)
    rng = np.random.default_rng(100 * q + k)
    support = rng.choice(len(worlds), size=q * k, replace=False)
    weights = rng.dirichlet(np.ones(len(support)))
    rows = rng.dirichlet(np.ones(k), size=q)
    p = .3 * rows[np.arange(q), worlds].prod(axis=1)
    p[support] += .7 * weights
    base = Belief(worlds[support], weights, .7, rows, np.ones_like(rows, dtype=bool), .3)
    return base, worlds, p


def marginal_table(worlds, p, columns, k):
    table = np.zeros((k,) * len(columns))
    np.add.at(table, tuple(worlds[:, j] for j in columns), p)
    return table


def project_table(worlds, p, blocks, k):
    out = np.ones(len(p))
    for group in blocks:
        table = marginal_table(worlds, p, group, k)
        out *= table[tuple(worlds[:, j] for j in group)]
    return out


def assert_forecasts(belief, worlds, p, k):
    assert_close(belief.probabilities(worlds), p, atol=1e-13)
    marg = np.stack([marginal_table(worlds, p, (j,), k) for j in range(worlds.shape[1])])
    assert_close(belief.marginals(), marg, atol=1e-13)
    truth_index = int(p.argmax())
    truth = worlds[truth_index]
    actual = belief.forecast_scores(truth)
    targets = np.arange(len(worlds)) == truth_index
    assert actual["joint_nll"] == approx(-np.log(p[truth_index]))
    assert actual["joint_brier"] == approx(np.square(p - targets).sum())
    top = marg == marg.max(axis=1, keepdims=True)
    assert actual["single_top1"] == approx(
        np.mean(top[np.arange(len(truth)), truth] / top.sum(axis=1))
    )


@pytest.mark.parametrize("q,k", product((3, 4), repeat=2))
def test_every_partition_preserves_block_marginals_and_matches_dense_scores(q, k):
    base, worlds, p = legacy_distribution(q, k)
    groups = list(partitions(range(q)))
    assert len(groups) == {3: 5, 4: 15}[q]
    unknown = np.ones(q, dtype=bool)
    route = np.array([1, 0, 1, 2])
    fees = np.linspace(1., 2., k)
    dist = np.abs(np.subtract.outer(np.arange(k + 1), np.arange(k + 1))).astype(float)
    d = np.linspace(.35, .9, q)
    by_prefix, by_cost = event_tree(worlds, route, k, unknown, dist,
                                    np.broadcast_to(d[:, None], (q, k)), fees, 23.)
    for blocks in groups:
        expected = project_table(worlds, p, blocks, k)
        belief = project_belief(base, blocks)
        assert_forecasts(belief, worlds, expected, k)
        assert_close(prefix_completion_probs(belief, route, unknown, d),
                                   expected @ by_prefix, atol=1e-13)
        cost = route_expected_costs(belief, route[None], k, unknown, dist, d, fees, 23.)
        assert cost[0] == approx(expected @ by_cost)


def crossed_mixture(q, k):
    """Crossing partitions have overlapping support, hence a nonzero Brier cross term."""
    _, worlds, p = legacy_distribution(q, k)
    components, probabilities = [], []
    for source, split in [(p, (tuple(range(0, q, 2)), tuple(range(1, q, 2)))),
                          (p[::-1], ((0,), tuple(range(1, q))))]:
        component = []
        for group in split:
            table = marginal_table(worlds, source, group, k)
            if len(group) == 1:
                block = FactorBlock.categorical(group[0], table)
            else:
                block = FactorBlock.tabular(group, configurations(len(group), k), table.ravel(), k)
            component.append(block)
        components.append(component)
        probabilities.append(project_table(worlds, source, split, k))
    weights = np.array([.37, .63])
    return FactorizedBelief.mixture(weights, components), worlds, weights @ probabilities


@pytest.mark.parametrize("q,k", product((3, 4), repeat=2))
def test_mixture_of_different_partitions_and_bayes_updates(q, k):
    belief, worlds, p = crossed_mixture(q, k)
    assert_forecasts(belief, worlds, p, k)
    evidence = np.linspace(.04, .96, q*k).reshape(q, k)
    evidence[0, 1] = 0.
    unnormalized = p * evidence[np.arange(q), worlds].prod(axis=1)
    mass, after = belief.condition(evidence)
    assert mass == approx(unnormalized.sum())
    assert_forecasts(after, worlds, unnormalized / mass, k)
    assert_forecasts(belief, worlds, p, k)


@pytest.mark.parametrize("p_open", [0., .53, 1.])
@pytest.mark.parametrize("q,k", product((3, 4), repeat=2))
def test_one_visibility_draw_is_shared_by_all_objects_on_each_inspection(p_open, q, k):
    site, d = 1, .68
    prior, worlds, p = crossed_mixture(q, k)
    active = np.ones(q, bool)
    active[1] = False
    total = 0.
    for outcome in product((False, True), repeat=active.sum()):
        hits = np.zeros(q, dtype=bool)
        hits[active] = outcome
        # Conditional on the common opening event, independently toss each present object's coin.
        hit_prob = np.where(worlds[:, active] == site, d, 0.)
        observed_if_open = np.where(hits[active], hit_prob, 1. - hit_prob).prod(axis=1)
        likelihood = p_open * observed_if_open + (1. - p_open) * (not hits.any())
        joint = p * likelihood
        mass, after = prior.condition_visit_shared_occlusion(site, hits, p_open, d, unfound=active)
        assert mass == approx(joint.sum())
        if mass:
            assert_close(after.probabilities(worlds), joint / mass, atol=1e-13)
        else:
            assert after is None
        total += mass
    assert total == approx(1.)


def event_tree(worlds, route, start, unfound, dist, detection, inspection, penalty, p_open=1.):
    """Propagate the full distribution over found-bit sets in each fixed world.

    Charge each still-searching path when it takes a step. This oracle uses no
    block decomposition, completion-rate formula, route score or posterior API.
    """
    n, q = worlds.shape
    finished = 2**q - 1
    initial = sum(1 << j for j in range(q) if not unfound[j])
    mass = np.zeros((n, finished + 1))
    mass[:, initial] = 1.
    prefix = [mass[:, finished].copy()]
    spent = np.zeros(n)
    pos = start
    for site in route:
        spent += mass[:, :finished].sum(axis=1) * (dist[pos, site] + inspection[site])
        before = mass.copy()
        for j in range(q):
            bit = 1 << j
            missing = np.flatnonzero((np.arange(finished + 1) & bit) == 0)
            hit = (worlds[:, j] == site) * detection[j, site]
            moved = mass[:, missing] * hit[:, None]
            mass[:, missing] -= moved
            mass[:, missing | bit] += moved
        mass = p_open * mass + (1. - p_open) * before
        prefix.append(mass[:, finished].copy())
        pos = site
    spent += penalty * mass[:, :finished].sum(axis=1)
    return np.stack(prefix, axis=1), spent


@pytest.mark.parametrize("q,k", product((3, 4), repeat=2))
@pytest.mark.parametrize("p_open", [1., .59])
def test_repeated_prefix_costs_and_same_library_voi_by_event_enumeration(q, k, p_open):
    belief, worlds, p = crossed_mixture(q, k)
    unknown = np.ones(q, dtype=bool)
    unknown[1] = False
    detection = np.linspace(.25, .9, q*k).reshape(q, k)
    fees = np.arange(1., k + 1)
    dist = np.abs(np.subtract.outer(np.arange(k + 1), np.arange(k + 1))).astype(float)
    routes = np.array([[0, 0, 1, 2], [2, 1, 0, 1], [1, 2, 1, 0]], dtype=int)
    world_cost = []
    for route in routes:
        complete, spent = event_tree(worlds, route, k, unknown, dist, detection, fees, 37., p_open)
        assert_close(prefix_completion_probs(belief, route, unknown, detection,
                                                           p_open_vis=p_open), p @ complete, atol=1e-13)
        world_cost.append(spent)
    world_cost = np.column_stack(world_cost)
    kwargs = dict(det_prob=detection, inspect_cost=fees, fail_penalty=37., p_open_vis=p_open)
    costs = p @ world_cost
    assert_close(route_expected_costs(belief, routes, k, unknown, dist, **kwargs), costs)
    expected = np.zeros(q)
    for j in np.flatnonzero(unknown):
        informed = 0.
        for site in range(k):
            branch = p * (worlds[:, j] == site)
            informed += (branch @ world_cost).min()
        expected[j] = costs.min() - informed
    got = shared_library_voi(belief, routes, k, unknown, dist, **kwargs)
    assert_close(got, expected, atol=5e-13)
    assert np.min(got) >= -1e-12 and np.max(got) > 1e-6


def test_empty_route_and_already_resolved_queries():
    belief, _, _ = crossed_mixture(3, 3)
    dist = np.ones((4, 4)) - np.eye(4)
    route = np.array([], dtype=int)
    for found_all, expected_penalty in [(False, 29.), (True, 0.)]:
        unknown = np.full(3, not found_all)
        np.testing.assert_array_equal(prefix_completion_probs(belief, route, unknown, .6),
                                      [float(found_all)])
        np.testing.assert_array_equal(route_expected_costs(belief, route[None], 3, unknown,
                                                           dist, .6, fail_penalty=29.),
                                      [expected_penalty])
    row = run_revisitable_episode(belief, [1, 2, 0], dist, 3, det_prob=.85, H_max=0,
                                  max_revisits=2, fail_penalty=29.)
    assert not row["found_all"] and row["inspections"] == 0
    assert row["total_cost"] == 0. and row["penalized_cost"] == 29.


def test_zero_mass_and_tie_averaged_accuracy():
    belief = FactorizedBelief([FactorBlock.categorical(0, [.5, 0., .5]),
                               FactorBlock.categorical(1, [0., 1., 0.])])
    assert belief.forecast_scores([2, 1])["single_top1"] == approx(.75)
    assert np.isposinf(belief.forecast_scores([1, 1])["joint_nll"])
    mass, post = belief.condition([[0., 1., 0.], [1., 1., 1.]])
    assert mass == 0. and post is None


def test_perfect_observations_preserve_legacy_episode_actions_and_cost():
    q, k = 3, 4
    base, worlds, _ = legacy_distribution(q, k)
    belief = project_belief(base, [tuple(range(q))])
    # Nonuniform weights and distances exercise state-dependent ordering.
    pos = np.array([0., 1.3, 3.1, 7.2, 2.])
    dist = np.abs(pos[:, None] - pos)
    unknown = np.ones(q, dtype=bool)
    routes = make_routes(base, k, unknown, np.zeros(k, dtype=bool), dist)
    legacy_scores = score_queries(base, routes, k, unknown, dist)
    costs = route_expected_costs(belief, routes, k, unknown, dist, 1.)
    assert costs.min() == approx(legacy_scores.baseline_cost)
    assert_close(shared_library_voi(belief, routes, k, unknown, dist, 1.),
                               legacy_scores.voi, atol=5e-13)
    for truth in worlds[::7]:
        old = run_episode(base, truth, dist, k, ask_budget=0, return_trace=True)
        new = run_revisitable_episode(belief, truth, dist, k, det_prob=1., H_max=k,
                                      max_revisits=1, ask_budget=0)
        assert new["found_all"] and new["revisits"] == 0
        assert new["inspections"] == old["visits"]
        assert new["travel_meters"] == approx(old["travel_meters"])
        assert new["total_cost"] == approx(old["total_cost"])
        assert new["penalized_cost"] == approx(old["total_cost"])
        assert new["trace"] == old["trace"]
        old_paid = run_episode(base, truth, dist, k, ask_cost=1., return_trace=True)
        new_paid = run_revisitable_episode(belief, truth, dist, k, det_prob=1., H_max=k,
                                           max_revisits=1, query_rule="voi", ask_cost=1.)
        assert new_paid["trace"] == old_paid["trace"]
        assert new_paid["penalized_cost"] == approx(old_paid["total_cost"])


def test_noisy_detections_replay_and_respect_horizon():
    belief = FactorizedBelief([FactorBlock.categorical(j, [1.]) for j in range(2)])
    dist = np.array([[0., 3.], [3., 0.]])
    kwargs = dict(det_prob=.5, H_max=2, max_revisits=2, inspect_cost=2., fail_penalty=17.)
    outcomes = set()
    for seed in range(32):
        row = run_revisitable_episode(belief, [0, 0], dist, 1, episode_seed=seed, **kwargs)
        again = run_revisitable_episode(belief, [0, 0], dist, 1, episode_seed=seed, **kwargs)
        assert row == again
        assert row["inspections"] in (1, 2)
        assert row["revisits"] == row["inspections"] - 1
        assert row["travel_meters"] == 3.
        assert row["total_cost"] == 3 + 2 * row["inspections"]
        assert row["penalized_cost"] == row["total_cost"] + 17 * (not row["found_all"])
        outcomes.add((row["inspections"], row["found_all"]))
    assert outcomes == {(1, True), (2, True), (2, False)}


def test_routes_respect_prior_counts_and_remaining_horizon():
    belief, _, _ = crossed_mixture(3, 3)
    dist = np.ones((4, 4)) - np.eye(4)
    counts = np.array([2, 1, 0])
    routes = make_revisitable_routes(belief, 3, [True]*3, counts, dist, .65,
                                     H_max=2, max_revisits=2)
    assert len(routes) > 0
    for route in routes:
        assert 0 < len(route) <= 2
        assert np.all(counts + np.bincount(route, minlength=3) <= 2)


def test_invalid_partition_evidence_and_sensor():
    base, _, _ = legacy_distribution(3, 3)
    for groups in (((0, 1), (1, 2)), ((0,), (2,)), ((0, 3), (1, 2))):
        with pytest.raises(ValueError):
            project_belief(base, groups)
    belief = project_belief(base, [(0, 2), (1,)])
    with pytest.raises(ValueError):
        belief.condition(np.full((3, 3), 1.01))
    with pytest.raises(ValueError):
        belief.condition_visit_shared_occlusion(0, [False]*3, -0.01, .85)
    with pytest.raises(ValueError):
        prefix_completion_probs(belief, [0, 1], [True]*3, 1.1)


@pytest.mark.parametrize("p_open", [1., .67])
def test_common_noise_keys_survive_reordered_actions(p_open):
    # The two hubs induce opposite first visits. Each true object was unreachable
    # before its own site's first visit, so both arms must toss the same coin there.
    belief = FactorizedBelief([FactorBlock.categorical(0, [1., 0.]),
                               FactorBlock.categorical(1, [0., 1.])])
    maps = [np.abs(np.subtract.outer([0., 5., hub], [0., 5., hub]))
            for hub in (.1, 4.9)]
    seen = set()
    for seed in range(12):
        episodes = [run_revisitable_episode(belief, [0, 1], dist, 2, H_max=4,
                                            max_revisits=2, det_prob=.6,
                                            p_open_vis=p_open, episode_seed=seed)
                    for dist in maps]
        assert [run["trace"][0]["pos"] for run in episodes] == [0, 1]
        for site in range(2):
            first_visits = [next(e for e in run["trace"] if e["pos"] == site)
                            for run in episodes]
            assert all(e["visit_number"] == 1 for e in first_visits)
            hits = [e["detected"][site] for e in first_visits]
            assert hits[0] == hits[1]
            seen.add(bool(hits[0]))
    assert seen == {True, False}



def test_public_pair_exposure_and_empirical_mi_spectral():
    # Two independent binary causes, each observed twice through distinct objects.
    obs = np.array([(a, a, b, b) for a, b in product(range(2), repeat=2)] * 8)
    counts, n_eff = public_coexposure_counts(obs, 2)
    mi = exposure_mi_scores(counts, n_eff, shrinkage=0.)
    assert mi[0, 1] == approx(np.log(2))
    assert mi[0, 2] == approx(0.)
    partitions = exposure_mi_spectral(counts, n_eff)
    assert tuple(map(len, partitions)) == (1, 2, 3, 4)
    assert partitions[1] == ((0, 1), (2, 3))
    assert partitions == exposure_mi_spectral(counts, n_eff)
    all_candidates = candidate_partitions(np.zeros((4, 4)), n_eff, pair_counts=counts)
    assert set(partitions) <= set(all_candidates)
    # Exposure correction changes the empirical contingency table itself.
    sparse = np.array([[0, 0], [1, 1], [-1, 1]])
    prob = np.array([.25, 1., 1.])[:, None, None]
    weighted, eff = public_coexposure_counts(sparse, 2, pair_propensity=prob)
    np.testing.assert_array_equal(weighted[0, 1], [[4., 0], [0, 1.]])
    assert eff[0, 1] == approx(25 / 17)
    with pytest.raises(ValueError, match="zero observation propensity"):
        public_coexposure_counts(sparse, 2, pair_propensity=0.)
    # Same exposure pattern, different observed categories gives different MI.
    shuffled = obs.copy()
    shuffled[:, 1] = shuffled[:, 2]
    shuffled_counts, _ = public_coexposure_counts(shuffled, 2)
    assert exposure_mi_scores(shuffled_counts)[0, 1] == approx(0.)


def test_threshold_connected_components_and_matched_random_control():
    a = np.eye(5)
    e = np.zeros_like(a)
    for i, j, strength, count in [(0, 3, .8, 4), (1, 3, .7, 5), (2, 4, .9, .1)]:
        a[i, j] = a[j, i] = strength
        e[i, j] = e[j, i] = count
    partition = gate_threshold_cc(a, e, .7, 1.)
    assert partition == ((0, 1, 3), (2,), (4,))
    randomized = random_size_matched(partition, seed=17)
    assert random_size_matched(partition, seed=17) == randomized
    assert sorted(map(len, randomized)) == [1, 1, 3]
    assert sorted(i for group in randomized for i in group) == list(range(5))


def test_chow_liu_overlapping_edges_condition_prefix_and_brier():
    # A nondegenerate Markov chain is recovered exactly from its two edge marginals.
    worlds = configurations(3, 2)
    root = np.array([.63, .37])
    t01 = np.array([[.92, .08], [.12, .88]])
    t12 = np.array([[.87, .13], [.06, .94]])
    a, b, c = worlds.T
    p = root[a] * t01[a, b] * t12[b, c]
    base = Belief(worlds, p, 1., np.full((3, 2), .5), np.ones((3, 2), bool), 0.)
    tree = chow_liu_tree(base)
    assert_forecasts(tree, worlds, p, 2)
    likelihood = np.array([[.8, .2], [.3, .5], [.0, 1.]])
    mass, branch = tree.condition(likelihood)
    joint = p * likelihood[np.arange(3), worlds].prod(1)
    assert mass == approx(joint.sum())
    assert_forecasts(branch, worlds, joint / joint.sum(), 2)
    assert tree.condition(np.zeros((3, 2))) == (0., None)
    route = [1, 1, 0]
    active = np.array([True, True, True])
    detection = np.full((3, 2), .7)
    dense_prefix, _ = event_tree(worlds, route, 0, active, np.zeros((2, 2)),
                                 detection, np.ones(2), 0.)
    assert_close(prefix_completion_probs(tree, route, active, detection), p @ dense_prefix)
    q = 32
    long_prior = Belief(np.array([[0] * q, [1] * q]), np.array([.5, .5]), .8,
                        np.full((q, 2), .5), np.ones((q, 2), bool), .2)
    large_tree = chow_liu_tree(long_prior)
    assert large_tree.probabilities(np.zeros((1, q), int))[0] == approx(.5 * .9 ** (q - 1))


def test_decision_selector_and_household_held_out_weight_fit():
    q = 3
    base = Belief(np.array([[0, 0, 0], [1, 1, 1]]), np.array([.5, .5]), 1.,
                  np.full((q, 2), .5), np.ones((q, 2), bool), 0.)
    full, single = ((0, 1, 2),), ((0,), (1,), (2,))
    examples = [DecisionExample(h, base, base, np.ones((q, q)), np.zeros((q, q)),
                                np.array([[0, 1], [1, 0]]), np.ones((2, 2)))
                for h in ['a', 'b', 'c']]
    chosen, diagnostics = decision_aligned_selector(examples[0], weights=[0, 0, 1, 1],
                                                    return_scores=True)
    assert chosen == full
    assert diagnostics[full]['features'][2:] == approx([0., 0.])
    assert min(diagnostics[single]['features'][2:]) > 0
    assert decision_aligned_selector(examples[0], weights=[0, 1, 0, 0]) == single
    full_ref = project_belief(base, full)
    independent_ref = project_belief(base, single)
    grid = [[0, 1, 0, 0], [0, 0, 1, 0]]
    fit = fit_selector_weights(examples, [full_ref, independent_ref, independent_ref], grid)
    assert fit['weights'] == [0, 1, 0, 0]
    assert {row['household_id'] for row in fit['folds']} == {'a', 'b', 'c'}
    assert fit['folds'][0]['weights'] == [0, 1, 0, 0]
    assert fit['crossfit_loss'] > 0
    with pytest.raises(ValueError, match="separate public validation reference"):
        fit_selector_weights(examples, [base] * 3, grid)


def test_candidate_library_uses_empirical_quantiles_and_all_spectral_sizes():
    rng = np.random.default_rng(37)
    upper = np.triu(rng.random((7, 7)), k=1)
    scores = upper + upper.T
    exposure = np.full_like(scores, 9.)
    exposure[1, 2] = exposure[2, 1] = 0.
    upper_scores = scores[np.triu(exposure >= 2., k=1)]
    levels = (0., .3, .83, 1.)
    pool = candidate_partitions(scores, exposure, thresholds=(), quantiles=levels, min_n_eff=2.)
    assert {len(part) for part in pool} == set(range(1, 8))
    for cutoff in np.quantile(upper_scores, levels):
        assert gate_threshold_cc(scores, exposure, cutoff, 2.) in pool


def test_shared_miss_tree_mixture_brier_without_enumerating_large_joint():
    q = 32
    pair = np.array([[0] * q, [1] * q])
    base = Belief(pair, np.array([.7, .3]), 1., np.full((q, 2), .5),
                  np.ones((q, 2), bool), 0.)
    tree = chow_liu_tree(base)
    mass, after = tree.condition_visit_shared_occlusion(0, np.zeros(q, bool), .6, .5)
    expected = np.array([.7 * (.4 + .6 * .5 ** q), .3])
    assert mass == approx(expected.sum())
    expected /= expected.sum()
    assert_close(after.probabilities(pair), expected)
    assert after.forecast_scores(pair[0])["joint_brier"] == approx(2 * expected[1] ** 2)


def test_cross_partition_particle_and_product_tails_survive_conditioning():
    q, k = 4, 3
    base, worlds, p = legacy_distribution(q, k)
    partitions = [((3, 1), (2, 0)), ((1, 2), (0, 3))]
    predicted = FactorizedBelief.mixture([.4, .6], [project_belief(base, part) for part in partitions])
    truth_mass = sum(w * project_table(worlds, p, part, k) for w, part in zip((.4, .6), partitions))
    assert_forecasts(predicted, worlds, truth_mass, k)
    likelihood = np.full((q, k), .9)
    likelihood[:, 0] = .07
    evidence = likelihood[np.arange(q), worlds].prod(axis=1)
    z, updated = predicted.condition(likelihood)
    assert z == approx(truth_mass @ evidence)
    assert_forecasts(updated, worlds, truth_mass * evidence / z, k)


@pytest.mark.parametrize("restricted", [False, True])
def test_m1_independent_blocks_preserve_legacy_paid_and_no_query_actions(restricted):
    # Site 4 belongs to the physical map but has no mass. Full-map HOMER
    # includes it in every complete candidate; the restricted map filters it.
    p = np.array([[.25, .5, .25, 0., 0.], [0., .25, .25, .5, 0.],
                  [.5, 0., .25, .25, 0.]])
    q, r = p.shape
    trained = p > 0
    trained[0, 1] = False  # Preserve the trained-slot diagnostic separately.
    legal = p > 0 if restricted else None
    independent = Belief(np.empty((0, q), int), np.empty(0), 0., p, trained, 1., legal)
    blocks = project_belief(independent, ((2,), (0,), (1,)))
    states = configurations(q, r)
    w = p[np.arange(q), states].prod(axis=1)
    dense = Belief(states[w > 0], w[w > 0], 1., p, trained, 0., legal)
    positions = np.array([0., 2., 5., 11., 18., 4.])
    dist = np.abs(positions[:, None] - positions)
    active = np.ones(q, bool)
    visits = np.zeros(r, int)
    ref = make_routes(dense, r, active, visits > 0, dist)
    for horizon in (2, r):
        routes = make_revisitable_routes(blocks, r, active, visits, dist, 1., H_max=horizon,
                                         max_revisits=1)
        np.testing.assert_array_equal(routes, np.unique(ref[:, :horizon], axis=0))
    truth = np.array([1, 3, 0])
    for query in ("none", "voi"):
        kwargs = dict(query_rule=query, ask_cost=.125, return_trace=True)
        old = run_episode(dense, truth, dist, r, **kwargs)
        new = run_revisitable_episode(blocks, truth, dist, r, **kwargs)
        assert old["asks"] == int(query == "voi")
        assert old["trace"] == new["trace"]
        assert old["total_cost"] == new["penalized_cost"]
        assert old["oos_answer"] == new["oos_answer"]


def test_perfect_factorized_routes_share_legacy_answer_cutoff_and_order():
    # The rare answer at site 2 would create an extra candidate; legacy skips it.
    r = 5
    rare = 2.**-36
    pair = np.zeros((r, r))
    pair[4] = (1-rare) * np.array([.18, .02, .18, .56, .06])
    pair[2] = rare * np.array([.22, .30, .04, .04, .40])
    third = np.array([.10, .12, .14, .49, .15])
    b = FactorizedBelief([FactorBlock.tabular((0, 1), configurations(2, r), pair.ravel(), r),
                          FactorBlock.categorical(2, third)])
    worlds = configurations(3, r)
    w = pair[worlds[:, 0], worlds[:, 1]] * third[worlds[:, 2]]
    marg = b.marginals()
    dense = Belief(worlds[w > 0], w[w > 0], 1., marg, marg > 0, 0., marg > 0)
    pos = np.array([9.7, 1.5, 5.2, 4.2, 6.2, 4.4])
    dist = abs(pos[:, None] - pos)
    active = np.ones(3, bool)
    counts = np.zeros(r, int)
    expected = make_routes(dense, r, active, counts > 0, dist)
    actual = make_revisitable_routes(b, r, active, counts, dist, 1., H_max=r, max_revisits=1)
    np.testing.assert_array_equal(actual, expected)
    for truth in ([4, 3, 0], [2, 3, 1]):
        kwargs = dict(query_rule="voi", ask_cost=.125, return_trace=True)
        old = run_episode(dense, truth, dist, r, **kwargs)
        new = run_revisitable_episode(b, truth, dist, r, **kwargs)
        assert old["asks"] == new["asks"] == 1
        assert old["ask_object"] == new["ask_object"]
        assert old["ask_answer"] == new["ask_answer"]
        assert [(e["action"], e["pos"]) for e in old["trace"]] == [
            (e["action"], e["pos"]) for e in new["trace"]]
        assert old["total_cost"] == new["penalized_cost"]


def test_mismatched_sensor_updates_use_model_and_sampling_uses_environment():
    b = FactorizedBelief([FactorBlock.categorical(0, [1.])])
    dist = np.zeros((1, 1))
    common = dict(H_max=2, max_revisits=2, episode_seed=241, fail_penalty=19.)
    # Constraint d_env=1 and an open gate guarantees detection on the first visit.
    hit = run_revisitable_episode(b, [0], dist, 0, det_prob=.2, d_env=1.,
                                  p_open_vis=.5, p_open_env=1., **common)
    assert hit["termination"] == "complete"
    assert hit["trace"][0]["observation_probability"] == approx(.1)
    # A closed environment gate yields no detections, even under optimistic filtering.
    miss = run_revisitable_episode(b, [0], dist, 0, det_prob=.8, d_env=.6,
                                   p_open_vis=.5, p_open_env=0., **common)
    assert miss["termination"] == "horizon_exhausted" and miss["revisits"] == 1
    assert miss["penalized_cost"] == miss["total_cost"] + 19.
    assert_close([row["observation_probability"] for row in miss["trace"]], [.6, .6])
    impossible = run_revisitable_episode(b, [0], dist, 0, det_prob=1.,
                                         p_open_env=0., **common)
    assert impossible["termination"] == "zero_model_evidence"
    assert impossible["impossible_observation"] and not impossible["found_all"]
    assert impossible["inspections"] == 1 and impossible["penalized_cost"] == 20.


def test_rare_positive_joint_has_finite_log_score():
    tiny = 1.e-150
    blocks = [FactorBlock.categorical(i, [tiny, 1.]) for i in range(3)]
    b = FactorizedBelief(blocks)
    assert b.forecast_scores([0, 0, 0])["joint_nll"] == approx(-3 * np.log(tiny))


def test_long_shared_gate_revisit_route_against_detection_event_tree():
    q, k = 3, 4
    b, worlds, prior = crossed_mixture(q, k)
    route = np.tile(np.arange(k), 4)
    active = np.ones(q, bool)
    d = np.linspace(.31, .91, q*k).reshape(q, k)
    dist = np.ones((k, k)) - np.eye(k)
    p_open = .72
    direct, spent = event_tree(worlds, route, 0, active, dist, d, np.ones(k), 23., p_open)
    assert_close(prefix_completion_probs(b, route, active, d, p_open_vis=p_open), prior @ direct)
    costs = route_expected_costs(b, route[None], 0, active, dist, d, fail_penalty=23., p_open_vis=p_open)
    assert costs[0] == approx(prior @ spent)


def test_library_contains_immediate_and_leave_and_return_proposals():
    belief, _, _ = crossed_mixture(3, 3)
    routes = make_revisitable_routes(belief, 3, [True]*3, np.zeros(3, int),
                                     np.ones((4, 4)) - np.eye(4), .7,
                                     H_max=4, max_revisits=2)
    for site in range(3):
        assert any(a == b == site for a, b in routes[:, :2])
        assert any(a == c == site and b != site for a, b, c in routes[:, :3])


def test_perfect_sensor_matches_default_legacy_query_policy():
    base, _, _ = legacy_distribution(3, 4)
    positions = np.array([0., 130., 310., 720., 200.])
    dist = np.abs(positions[:, None] - positions)
    truth = [1, 0, 2]
    prior = project_belief(base, [(0, 1, 2)])
    old = run_episode(base, truth, dist, 4, return_trace=True)
    new = run_revisitable_episode(prior, truth, dist, 4)
    assert old["asks"] == new["asks"] == 1
    assert new["trace"] == old["trace"]
    assert new["penalized_cost"] == old["total_cost"]
