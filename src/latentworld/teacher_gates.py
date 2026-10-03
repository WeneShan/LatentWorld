"""Task quality and meaningful memory dependence are independent requirements."""
from collections import defaultdict

import numpy as np

from .v3_metrics import teacher_gate


def paired_scene_ci(rows, other, metric='ndcg', bank='state'):
    if len(rows) != len(other):
        raise ValueError('Memory interventions must use identical queries')
    differences = defaultdict(list)
    for a, b in zip(rows, other):
        keys = ('scene', 'prefix', 'bank', 'kind', 'subject', 'candidates', 'positives', 'time', 'at_time', 'from_time')
        if any(a[k] != b[k] for k in keys):
            raise ValueError('Memory intervention query mismatch')
        if a['bank'] == bank:
            differences[a['scene']].append(a[metric] - b[metric])
    if len(differences) < 2:
        return {'mean': None, 'ci95': [None, None], 'scenes': len(differences)}
    values = np.array([np.mean(v) for v in differences.values()])
    rng = np.random.default_rng(0)
    samples = values[rng.integers(0, len(values), size=(1000, len(values)))].mean(1)
    return {'mean': float(values.mean()), 'ci95': np.quantile(samples, [.025, .975]).tolist(), 'scenes': len(values)}


def memory_gate(report, minimum_delta=1e-3, precision_factor=10.):
    """A global score bias is insufficient: use centered candidate logits too.

    Row permutation must leave a set read invariant; it is a numerical floor,
    never a perturbation which is required to change predictions.
    """
    if report.get('status') != 'completed':
        return {'passed': False, 'checks': {'complete_evaluation': False}}
    rows = report['rows']
    required = ('normal', 'zero', 'other_scene', 'row_permuted')
    if any(name not in rows or not rows[name] for name in required):
        return {'passed': False, 'checks': {'all_interventions_present': False}}
    stats = {}
    for variant in required[1:]:
        paired_scene_ci(rows['normal'], rows[variant])  # also validates query identity
        raw, centered = [], []
        for a, b in zip(rows['normal'], rows[variant]):
            x, y = np.asarray(a['logits']), np.asarray(b['logits'])
            raw.append(float(np.sqrt(np.mean((x - y) ** 2))))
            centered.append(float(np.sqrt(np.mean(((x - x.mean()) - (y - y.mean())) ** 2))))
        stats[variant] = {'raw_logit_rms_delta': float(np.mean(raw)),
                          'centered_logit_rms_delta': float(np.mean(centered))}
    floor = stats['row_permuted']['centered_logit_rms_delta']
    threshold = max(minimum_delta, precision_factor * floor)
    checks = {name + '_logits_depend_on_memory': stats[name]['centered_logit_rms_delta'] > threshold
              for name in ('zero', 'other_scene')}
    normal = report['summary']['normal']
    for name in ('zero', 'other_scene'):
        other = report['summary'][name]
        a = [normal.get('macro_known'), normal.get('macro_unknown')]
        b = [other.get('macro_known'), other.get('macro_unknown')]
        checks[name + '_history_drop'] = all(x is not None for x in a + b) and np.mean(a) - np.mean(b) >= .05
    comparison = paired_scene_ci(rows['normal'], rows['zero'])
    checks['ndcg_over_zero_memory'] = comparison['ci95'][0] is not None and comparison['ci95'][0] > 0
    # The architecture should yield constant candidate scores with zero memory.
    checks['zero_has_no_query_only_path'] = max(r['std'] for r in rows['zero']) < 1e-6
    checks['set_invariance'] = floor < minimum_delta
    return {'passed': all(checks.values()), 'checks': {k: bool(v) for k, v in checks.items()},
            'logit_statistics': stats, 'minimum_centered_delta': threshold, 'ndcg_over_zero': comparison}


def pilot_gate(report, controlled_accuracy, cfg):
    task = teacher_gate(report, controlled_accuracy)
    dependence = memory_gate(report, cfg.get('memory_gate_delta', 1e-3))
    return {'passed': task['passed'] and dependence['passed'], 'task': task, 'memory': dependence,
            'scope': 'teacher_only_pilot', 'authorizes_flow': False}
