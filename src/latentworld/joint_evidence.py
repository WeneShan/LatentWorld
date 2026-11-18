"""Observable co-inspection summaries and an exact, evaluation-only small HMM.

The HMM must NEVER be imported by a model forward path. Its hidden regime is
integrated out, not supplied as an oracle conditioning feature.
"""
import copy
import numpy as np
from .relation_evidence import EvidenceMemory, fingerprint


def object_key(record):
    return f"object::{record['category']}::{record['description']}"


class JointEvidenceMemory(EvidenceMemory):
    def __init__(self, context, objects, locations):
        super().__init__(context)
        if len(objects) != 2 or len({x['description'] for x in objects}) != 2:
            raise ValueError('v1 needs two publicly declared, distinct objects')
        self.object_keys = [object_key(x) for x in objects]
        for x, key in zip(objects, self.object_keys):
            self.nodes[key] = dict(x, key=key, type='object')
            self.descriptions[x['description']] = key
        self.locations = list(locations)
        self.co = {loc: {'counts': [0, 0, 0, 0], 'last_time': None} for loc in locations}

    def apply(self, event):
        if not event.get('exhaustive') or event['detection_probability'] != 1.:
            raise ValueError('Four-outcome co-inspection requires perfect local detection')
        if not super().apply(event):
            return False
        seen = {object_key(x) for x in event['records']}
        # [neither, only B, only A, both]; NOT global absence.
        outcome = 2 * (self.object_keys[0] in seen) + (self.object_keys[1] in seen)
        state = self.co[event['location']]
        state['counts'][outcome] += 1
        state['last_time'] = self.time
        return True

    def co_snapshot(self):
        return [{'objects': self.object_keys, 'location': loc,
                 'counts': list(v['counts']), 'opportunities': sum(v['counts']),
                 'age': self.time-v['last_time'] if v['last_time'] is not None else 0.,
                 'known': v['last_time'] is not None} for loc, v in self.co.items()]


def augment_rows(public, rows):
    mem = JointEvidenceMemory(public['context'], public['objects'], public['candidates'])
    result = []
    for row in rows:
        if not mem.apply(row['observation']):
            continue
        row = copy.deepcopy(row)
        existing = {n['key'] for n in row['graph']['nodes']}
        row['graph']['nodes'] += [dict(mem.nodes[k]) for k in mem.object_keys if k not in existing]
        row['evidence'] = mem.snapshot()
        row['co_observation'] = mem.co_snapshot()
        row['objects'] = list(mem.object_keys)
        row['candidates'] = list(mem.locations)
        if set(row['evidence']['registry']) != {n['key'] for n in row['graph']['nodes']}:
            raise ValueError('Public registry does not agree with replayed graph')
        result.append(row)
    return result


def regime_prior(regime, k=4):
    return np.eye(k).reshape(-1)/k if regime else np.ones(k*k)/(k*k)


class ExactBelief:
    """Offline filter over (unknown fixed regime, location A, location B)."""
    def __init__(self, k=4):
        self.k = k
        self.p = np.stack([regime_prior(r, k)*.5 for r in range(2)])

    def update(self, inspected, seen):
        prior = np.stack([regime_prior(r, self.k) for r in range(2)])
        self.p = .8*self.p + .2*self.p.sum(-1, keepdims=True)*prior
        locations = np.indices((self.k, self.k)).reshape(2, -1).T
        compatible = ((locations == inspected) == np.asarray(seen)[None]).all(-1)
        self.p *= compatible[None]
        if self.p.sum() <= 0:
            raise ValueError('Observation incompatible with controlled world')
        self.p /= self.p.sum()
        return self.p.sum(0).copy()


def gate(metrics, probes):
    """Fail closed, including absent/empty probe results."""
    checks = {
        'dynamic_f1': metrics['structure']['dynamic']['f1'] >= .99,
        'whole_graph': metrics['structure']['whole_graph_accuracy'] >= .95,
        'edge_attributes': min(metrics['edge_tolerance']) >= .95,
        'last_status': metrics['last_accuracy'] >= .99,
        'co_counts': min(metrics['co_tolerance']) >= .95,
        'co_age': metrics['co_age_tolerance'] >= .95,
        'co_known': metrics['co_known_accuracy'] >= .99,
        'positive_counts': all(v is not None and v >= .95 for v in metrics.get('positive_count_tolerance', {'missing':None}).values()),
        'paired_co': probes.get('co_pairs_both_correct', 0.) >= .95,
        'one_ten': probes.get('count_pairs_both_correct', 0.) >= .95,
        'permutation': probes.get('permutation_pass', False),
        'roundtrip': probes.get('roundtrip_pass', False),
    }
    return {'passed': all(checks.values()), 'checks': checks}
