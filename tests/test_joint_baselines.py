import numpy as np
import torch

from latentworld.joint_baselines import ObservationBaselines, joint_histogram, memory_vector, neighbor_targets


def test_same_window_positive_negative_and_next_step_prediction():
    obj = {'description': 'blue cup', 'category': 'cup'}
    rules = ObservationBaselines([obj], ['a', 'b', 'c', 'd'], .2)
    def event(location, seen):
        return {'location': location, 'records': [obj] if seen else [],
                'detection_probability': 1, 'exhaustive': True}
    rules.observe([event('a', True), event('b', False)])
    np.testing.assert_allclose(rules.forecast[0], [.85, .05, .05, .05])
    rules.observe([event('a', False), event('b', False)])
    m = rules.marginals()
    np.testing.assert_allclose(m['dynamic_bayes_product'][0], [.05, .05, .45, .45])
    np.testing.assert_allclose(m['last_seen'][0], [1, 0, 0, 0])
    np.testing.assert_array_equal(rules.checks, [2, 2, 0, 0])
    for prob in m.values():
        np.testing.assert_allclose(prob.sum(1), 1)


def test_knn_uses_role_alignment_and_returns_joint_exemplars():
    z = torch.arange(8.).reshape(4, 2)
    v = memory_vector(z, [1], [0, 3])
    permutation = torch.tensor([1, 0, 3, 2])
    torch.testing.assert_close(v, memory_vector(z[permutation], [0], [1, 2]))
    labels = neighbor_targets(torch.stack([v, v, v+2]), torch.tensor([0, 3, 2]), v[None], 2)
    p = joint_histogram(labels[0], 4)
    np.testing.assert_array_equal(labels, [[0, 3]])
    np.testing.assert_allclose(p.sum(), 1)
    assert p[0] == p[3] > p[1] == p[2] > 0
