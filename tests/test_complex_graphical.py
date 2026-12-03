import numpy as np

from latentworld.complex_graphical import (
    OnlineChowLiuForest,
    binary_auroc_auprc,
    exact_forest_posterior_and_sample,
)


def test_chow_liu_strict_causality():
    rng = np.random.default_rng(7)
    hist = np.zeros((20, 6, 4, 2), dtype=np.uint8)
    rst = np.zeros(20, dtype=bool)
    for s in range(20):
        m = int(rng.integers(4))
        for obj in range(6):
            if rng.random() < 0.6:
                hist[s, obj, m, 0] = 1
                hist[s, obj, m, 1] = 1
    clf = OnlineChowLiuForest(redraw=0.2, alpha=0.1, mi_thresh=0.1, beta=1.0)
    d1, s1 = clf.sample(hist, rst, list(range(6)), t=9, samples=256, rng=np.random.default_rng(11))

    # Mutate future steps > 9 arbitrarily.
    hist_fut = hist.copy()
    hist_fut[10:] = 1 - hist_fut[10:]
    rst_fut = rst.copy()
    rst_fut[10:] = True
    d2, s2 = clf.sample(hist_fut, rst_fut, list(range(6)), t=9, samples=256, rng=np.random.default_rng(11))
    np.testing.assert_array_equal(d1, d2)
    np.testing.assert_allclose(s1['mi'], s2['mi'], atol=0.0, rtol=0.0)


def test_chow_liu_recovers_mixed_forest_and_exact_tree_bp():
    rng = np.random.default_rng(42)
    # 6 objects: 0..3 coupled with identity bijection; 4..5 independent.
    steps = 80
    hist = np.zeros((steps, 6, 4, 2), dtype=np.uint8)
    rst = np.ones(steps, dtype=bool)  # fresh mode each step
    for s in range(steps):
        m = int(rng.integers(4))
        for obj in range(4):
            hist[s, obj, :, 0] = 1
            hist[s, obj, m, 1] = 1
        for obj in (4, 5):
            a = int(rng.integers(4))
            hist[s, obj, :, 0] = 1
            hist[s, obj, a, 1] = 1

    clf = OnlineChowLiuForest(redraw=0.2, alpha=0.05, mi_thresh=0.25, beta=1.0)
    state = clf.fit_query(hist, rst, list(range(6)), t=steps - 1)
    # All 3 edges of the forest must connect {0,1,2,3} and leave {4, 5} isolated!
    assert len(state['edges']) == 3
    for u, v in state['edges']:
        assert u < 4 and v < 4

    # Verify exact_forest_posterior_and_sample matches exact brute-force enumeration over 4^4 = 256 states.
    unary = np.array(
        [
            [0.6, 0.2, 0.1, 0.1],
            [0.25, 0.25, 0.25, 0.25],
            [0.1, 0.5, 0.2, 0.2],
            [0.25, 0.25, 0.25, 0.25],
        ],
        dtype=np.float64,
    )
    edges = [(0, 1), (1, 2), (1, 3)]
    aff = np.ones((4, 4, 4, 4), dtype=np.float64)
    for u, v in edges:
        aff[u, v] = np.eye(4) * 3.0 + 0.25
        aff[v, u] = aff[u, v].T

    # Brute-force exact joint distribution over all 256 states.
    exact = np.zeros((4, 4, 4, 4), dtype=np.float64)
    for a0 in range(4):
        for a1 in range(4):
            for a2 in range(4):
                for a3 in range(4):
                    p = unary[0, a0] * unary[1, a1] * unary[2, a2] * unary[3, a3]
                    p *= aff[0, 1, a0, a1] * aff[1, 2, a1, a2] * aff[1, 3, a1, a3]
                    exact[a0, a1, a2, a3] = p
    exact /= exact.sum()

    draws = exact_forest_posterior_and_sample(unary, edges, aff, beta=1.0, samples=40000, rng=np.random.default_rng(99))
    emp = np.zeros_like(exact)
    np.add.at(emp, (draws[:, 0], draws[:, 1], draws[:, 2], draws[:, 3]), 1.0)
    emp /= emp.sum()
    assert np.max(np.abs(emp - exact)) < 0.01


def test_binary_auroc_auprc_exact():
    y = np.array([1, 1, 0, 0])
    s_perf = np.array([0.9, 0.8, 0.2, 0.1])
    auroc, auprc = binary_auroc_auprc(y, s_perf)
    assert abs(auroc - 1.0) < 1e-9 and abs(auprc - 1.0) < 1e-9

    s_inv = np.array([0.1, 0.2, 0.8, 0.9])
    auroc_i, _ = binary_auroc_auprc(y, s_inv)
    assert abs(auroc_i - 0.0) < 1e-9
