import math
import numpy as np

from latentworld.extended_metrics import expected_calibration_error, score_extended


def test_deterministic_perfect_prediction():
    truth = np.array([1, 0, 1, 1])
    samples = np.tile(truth, (1024, 1))
    res = score_extended(samples, truth, k=2, hit_k=2, tie_rng=np.random.default_rng(0))
    assert res['found_all'] == 1.0
    assert res['progress'] == 1.0
    assert res['avg_checks'] == 4.0
    assert res['mrr'] == 1.0
    assert res['ndcg'] == 1.0
    assert res['hit_at_m'] == 1.0
    assert res['joint_brier'] == 0.0
    assert res['joint_nll'] < 0.002


def test_two_mode_linked_oracle_b1():
    # Exact 50/50 over [0,0,0,0] and [1,1,1,1]
    samples = np.vstack([np.zeros((512, 4), dtype=np.int64), np.ones((512, 4), dtype=np.int64)])
    truth = np.zeros(4, dtype=np.int64)
    checks = []
    for s in range(200):
        res = score_extended(samples, truth, k=2, hit_k=2, tie_rng=np.random.default_rng(s))
        checks.append(res['avg_checks'])
    assert res['found_all'] == 0.5
    assert res['progress'] == 0.5
    assert res['hit_at_m'] == 1.0
    assert np.isclose(res['mrr'], 0.75)
    assert np.isclose(res['ndcg'], 0.5 * (1.0 + 1.0 / math.log2(3.0)))
    assert np.isclose(res['joint_nll'], math.log(2.0), atol=0.01)
    assert 4.35 <= np.mean(checks) <= 4.65  # Exact expectation is 4.5


def test_four_mode_linked_oracle_b2():
    modes = np.array([[0, 1, 2, 3, 0, 1], [1, 2, 3, 0, 1, 2], [2, 3, 0, 1, 2, 3], [3, 0, 1, 2, 3, 0]])
    samples = np.repeat(modes, 256, axis=0)
    truth = modes[0]
    checks = []
    for s in range(200):
        res = score_extended(samples, truth, k=4, hit_k=4, tie_rng=np.random.default_rng(s))
        checks.append(res['avg_checks'])
    assert res['found_all'] == 0.25
    assert res['hit_at_m'] == 1.0
    assert np.isclose(res['mrr'], (1.0 + 0.5 + 1.0 / 3.0 + 0.25) / 4.0)
    assert np.isclose(res['joint_nll'], math.log(4.0), atol=0.01)
    assert 7.2 <= np.mean(checks) <= 7.8  # Exact expectation is 2.5 + 5 = 7.5


def test_uniform_independent_avg_checks_and_ece():
    all16 = np.array([[i & 1, (i >> 1) & 1, (i >> 2) & 1, (i >> 3) & 1] for i in range(16)], dtype=np.int64)
    samples = np.tile(all16, (64, 1))
    truth = np.array([1, 0, 1, 0])
    checks = [score_extended(samples, truth, k=2, hit_k=2, tie_rng=np.random.default_rng(s))['avg_checks'] for s in range(300)]
    res = score_extended(samples, truth, k=2, hit_k=2, tie_rng=np.random.default_rng(0))
    assert np.isclose(res['joint_nll'], math.log(16.0), atol=1e-6)
    assert 5.8 <= np.mean(checks) <= 6.2  # Exact expectation is 4 * 1.5 = 6.0
    assert np.isclose(expected_calibration_error([0.5, 0.5, 0.9, 0.9], [0.5, 0.5, 1.0, 0.8]), 0.0)
    assert expected_calibration_error([0.9, 0.9], [0.0, 0.0]) == 0.9
