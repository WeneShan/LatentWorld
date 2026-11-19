"""Causal observation evidence, independent of SGM's legacy edge counters.

This is a versioned extension, not a correction of old SGM artifacts. Negatives
require an exhaustive, perfect-detection inspection of the SAME location.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math

SCHEMA = 'relation_evidence_v1'
FIELDS = ('support', 'contradict', 'age', 'last_supported')


def evidence_score(support, contradict):
    """Laplace-smoothed historical support score, NOT a current-world probability."""
    if min(support, contradict) < 0 or not all(math.isfinite(v) for v in (support, contradict)):
        raise ValueError('Evidence counts must be finite and nonnegative')
    return (1.0 + support) / (2.0 + support + contradict)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


class EvidenceMemory:
    """Label builder only. Never passed to the learned online updater."""

    def __init__(self, context):
        self.nodes = {}
        self.descriptions = {}
        for node in context['nodes']:
            if node['type'] == 'object':
                raise ValueError('Initial context must not disclose unseen objects')
            self.nodes[node['id']] = dict(node, key=node['id'])
        self.initial_nodes = copy.deepcopy(self.nodes)
        self.static_edges = copy.deepcopy(context.get('edges', []))
        self.edges, self.node_counts, self.node_times, self.events = {}, {}, {}, {}
        self.time = 0.0

    def apply(self, event, *, world_time=None):
        event_id = event['event_id']
        digest = fingerprint(event)
        if event_id in self.events:
            if self.events[event_id] != digest:
                raise ValueError('Conflicting payloads for one event ID')
            return False
        # Event IDs and fingerprints still refer to the original sensor record.
        time = float(event['time'] if world_time is None else world_time)
        if not math.isfinite(time) or time < self.time:
            raise ValueError('Out-of-order/nonfinite observation time')
        location = event['location']
        if location not in self.nodes or self.nodes[location]['type'] != 'furniture':
            raise ValueError('Unknown observation location')
        exhaustive = bool(event.get('exhaustive', False))
        if exhaustive and float(event.get('detection_probability', 0)) != 1.0:
            raise ValueError('Exhaustive absence requires perfect detection in v1')
        positive, touched = set(), {location}
        for record in event.get('records', []):
            description = record['description']
            # Match SGMAgent's public description merge, not simulator object IDs.
            if description not in self.descriptions:
                key = f"object::{record['category']}::{description}"
                self.descriptions[description] = key
                self.nodes[key] = {'key': key, 'type': 'object', 'description': description,
                                   'category': record['category'], 'label': record.get('label', description)}
            key = self.descriptions[description]
            touched.add(key)
            positive.add((location, key, record['relation']))
        for key in positive:
            edge = self.edges.setdefault(key, {'support': 0, 'contradict': 0,
                                              'last_time': time, 'last_supported': True})
            edge['support'] += 1
            edge.update(last_time=time, last_supported=True)
        if exhaustive:
            for key, edge in self.edges.items():
                if key[0] == location and key not in positive:
                    edge['contradict'] += 1
                    edge.update(last_time=time, last_supported=False)
        for key in touched:
            self.node_counts[key] = self.node_counts.get(key, 0) + 1
            self.node_times[key] = time
        self.events[event_id] = digest
        self.time = time
        return True

    def snapshot(self):
        return {'time': self.time, 'registry': list(self.nodes),
                'node_features': {key: [math.log1p(self.node_counts.get(key, 0)),
                    math.log1p(self.time - self.node_times[key]) if key in self.node_times else 0.0,
                    float(key in self.node_times)] for key in self.nodes},
                'edges': {key: [float(edge['support']), float(edge['contradict']),
                    self.time - edge['last_time'], float(edge['last_supported'])]
                    for key, edge in self.edges.items()}}


def annotate_trace(rows):
    """Return initial + post-observation snapshots; graph GT is used offline only."""
    if not rows:
        raise ValueError('Empty trace')
    if any(row.get('test_accessed', True) for row in rows):
        raise ValueError('Missing no-test provenance')
    memory = EvidenceMemory(rows[0]['static_context'])
    initial = {'scene': rows[0]['scene'], 'step': 0, 'test_accessed': False,
               'graph': {'nodes': list(memory.initial_nodes.values()), 'edges': memory.static_edges},
               'evidence': memory.snapshot(), 'observation': None}
    output = [initial]
    for row in rows:
        if row['scene'] != rows[0]['scene']:
            raise ValueError('Mixed scenes in one trace')
        if not memory.apply(row['observation']):
            continue
        evidence = memory.snapshot()
        if set(evidence['registry']) != {node['key'] for node in row['graph']['nodes']}:
            raise ValueError('Observation-only registry does not match SGM graph nodes')
        graph_edges = {(e['source'], e['target'], e['relation']) for e in row['graph']['edges']}
        if not evidence['edges'].keys() <= graph_edges:
            raise ValueError('An observed relation is missing from the SGM memory graph')
        output.append({'scene': row['scene'], 'step': row['step'], 'test_accessed': False,
                       'graph': row['graph'], 'evidence': evidence,
                       'observation': copy.deepcopy(row['observation'])})
    return output


def update_registry(registry, event):
    """Online metadata only: never sees graph targets or accumulated evidence."""
    result = list(registry)
    by_description = {key.split('::', 2)[2]: key for key in result if key.startswith('object::')}
    if event['location'] not in result:
        raise ValueError('Unknown public location')
    for record in event.get('records', []):
        description = record['description']
        if description not in by_description:
            key = f"object::{record['category']}::{description}"
            result.append(key)
            by_description[description] = key
    return result
