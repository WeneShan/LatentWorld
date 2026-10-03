"""Public-reference interfaces for the rule-imitation ladder (never world targets)."""
import gzip
import hashlib
import json
import random
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import torch

from .common import digest, write_json
from .data import locations
from .flow_data import prefix_records
from .real_direct_data import rule_targets
from .state_data import seen_locations


def canonical_location(raw):
    match = re.fullmatch(r'location\s+(\d+)', raw)
    if not match:
        raise ValueError('Not a public location reference: ' + repr(raw))
    return f'location {int(match[1]):02d}'


@lru_cache(maxsize=50000)
def identity_code(namespace, key, dimension):
    if namespace == 'location':
        from .flow_model import location_reference_code
        return location_reference_code(canonical_location(key), dimension)
    # Object equality is EXACT public description, including underscores/case.
    # Never tokenize it, append category, or replace it with a hidden object_id.
    values = hashlib.shake_256((namespace + ':' + key).encode()).digest(dimension)
    return torch.tensor([1. if b & 1 else -1. for b in values])


def positive_indices(candidates, target_refs):
    targets = {canonical_location(c) for c in target_refs}
    return [i for i, c in enumerate(candidates) if canonical_location(c) in targets]


def mapping_audit(datasets, prior, output):
    """CPU-only P0: write EVERY query trace, and independently permute its mapping."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = dict(splits={}, test_accessed=False, identity='exact public description; canonical public location ID',
                  prior_id=digest(prior), truth_used_as_target=False)
    checks = {}
    for dataset in datasets:
        if dataset.split not in ('train', 'val'):
            raise ValueError('Test access is forbidden')
        count = Counter()
        rng = random.Random(817)
        path = output / (dataset.split + '_mapping.jsonl.gz')
        with gzip.open(path, 'wt') as stream:
            for scene in range(len(dataset)):
                public, labels, _ = dataset.load(scene)
                entry = dataset.entries[scene]
                if digest(public) != entry['observations_hash'] or digest(labels) != entry['world_hash']:
                    raise ValueError('Frozen trajectory changed')
                candidates = locations(public['context'])
                canonical = [canonical_location(c) for c in candidates]
                codes = [tuple(identity_code('location', c, 64).tolist()) for c in candidates]
                count['canonical_aliases'] += len(canonical) - len(set(canonical))
                if len(set(codes)) != len(set(canonical)):
                    raise ValueError('Identity hash collision')
                events = [s['observation'] for s in public['steps']]
                count['events'] += len(events)
                count['event_reference_present'] += sum(canonical_location(e['location']) in canonical for e in events)
                prefix_records(public['context'], events, events[-1]['time'])
                for p in range(len(events)):
                    target = rule_targets(public, p, prior)
                    q = target['query']
                    matches = [dict(event_index=i, event_time=e['time'], event_object_key=q.subject,
                        location_raw_id=e['location'], location_canonical_id=canonical_location(e['location']))
                        for i, e in enumerate(events[:p]) if any(r['description'] == q.subject for r in e['records'])]
                    latest = max((e['event_time'] for e in matches), default=None)
                    positive = positive_indices(candidates, target['positives'])
                    latest_refs = {e['location_canonical_id'] for e in matches if e['event_time'] == latest}
                    eligible = [j for j, c in enumerate(canonical) if not latest_refs or c in latest_refs]
                    peak_prior = max((target['prior_scores'][j] for j in eligible), default=None)
                    independent = [j for j in eligible if target['prior_scores'][j] == peak_prior]
                    count['independent_target_consistent'] += bool(independent) and independent == positive
                    order = list(range(len(candidates)))
                    rng.shuffle(order)
                    permuted = [candidates[i] for i in order]
                    actual = positive_indices(permuted, target['positives'])
                    expected = [j for j, i in enumerate(order) if i in positive]
                    # Recompute the original RULE after changing context candidate order too.
                    furniture = {n['id']: n for n in public['context']['nodes'] if n['type'] == 'furniture'}
                    perm_public = dict(public, context=dict(public['context'], nodes=[
                        n for n in public['context']['nodes'] if n['type'] != 'furniture'] + [furniture[c] for c in permuted]))
                    perm_rule = rule_targets(perm_public, p, prior)
                    consistent = actual == expected and set(perm_rule['positives']) == set(target['positives'])
                    count['queries'] += 1
                    count['target_present'] += bool(positive)
                    count['permutation_consistent'] += consistent
                    count[target['source']] += 1
                    count['multi_positive'] += len(positive) > 1
                    count['max_candidates'] = max(count['max_candidates'], len(candidates))
                    record = dict(scene=public['seed'], prefix=p, query_canonical_key=q.subject,
                        query_category=q.subject_category, source=target['source'], matched_events=matches,
                        rule_latest_events=[e for e in matches if e['event_time'] == latest],
                        candidates=[dict(index=j, raw_id=c, canonical_id=canonical_location(c),
                                         rule_score=target['scores'][j], prior_score=target['prior_scores'][j])
                                    for j, c in enumerate(candidates)],
                        independently_derived_positive_set=independent,
                        rule_positive_candidate_set=positive, rule_positive_references=list(target['positives']),
                        permutation=order, remapped_positive_set=actual, permutation_consistent=consistent)
                    stream.write(json.dumps(record) + '\n')
        count = dict(count)
        n = count['queries']
        report['splits'][dataset.split] = dict(count, target_present_rate=count['target_present'] / n,
            candidate_permutation_consistency=count['permutation_consistent'] / n, trace=str(path))
        checks[dataset.split + '/target_present'] = count['target_present'] == n
        checks[dataset.split + '/permutation'] = count['permutation_consistent'] == n
        checks[dataset.split + '/event_mapping'] = count['event_reference_present'] == count['events']
        checks[dataset.split + '/independent_target'] = count['independent_target_consistent'] == n
    report['gate'] = dict(passed=all(checks.values()), checks=checks)
    report['status'] = 'completed' if report['gate']['passed'] else 'quality_gate_failed'
    write_json(output / 'audit.json', report)
    write_json(output / 'status.json', dict(status=report['status'], gate=report['gate']))
    return report


def history_groups(events, subject, scene_summary=None):
    seen = seen_locations(events, subject)
    ordered = [seen[t] for t in sorted(seen)]
    transitions = sum(a != b for a, b in zip(ordered, ordered[1:]))
    if scene_summary is None:
        objects = {r['description'] for e in events for r in e['records']}
        any_moves = any(len(set.union(*seen_locations(events, o).values())) > 1 for o in objects) if objects else False
    else:
        objects, any_moves = scene_summary
    return dict(observed_once=len(seen) == 1,
                repeated_same=len(seen) > 1 and transitions == 0,
                moved_once=transitions == 1, moved=transitions > 0,
                multiple_objects_no_movement=len(objects) > 1 and not any_moves,
                multiple_objects_query_moves=len(objects) > 1 and transitions > 0,
                unseen=not seen)


def layout_text(context, location):
    nodes = {n['id']: n for n in context['nodes']}
    own = nodes[location]
    # Public semantics only; avoid leaking reference strings into pooled T5 keys.
    relations = []
    for edge in context['edges']:
        if location in (edge['source'], edge['target']):
            other = nodes[edge['target'] if edge['source'] == location else edge['source']]
            relations.append(f"{edge['relation']} {other['type']} {other['description']} {other['category']}")
    return f"{own['description']} {own['label']} {own['category']}; " + '; '.join(sorted(relations))


class ReferenceCorpus:
    """Only observed fact tuples become inputs. Rule answers stay in target metadata."""
    def __init__(self, dataset, prior, cfg, stage, encoder=None):
        if dataset.split not in ('train', 'val'):
            raise ValueError('No test corpus in this diagnostic')
        self.dataset, self.prior, self.cfg, self.stage = dataset, prior, cfg, stage
        self.scenes, self.examples = [], []
        self.encoder = encoder
        for si in range(len(dataset)):
            public, _, _ = dataset.load(si)
            options = locations(public['context'])
            nodes = {n['id']: n for n in public['context']['nodes']}
            events = [s['observation'] for s in public['steps']]
            facts, offsets = [], [0]
            for ei, e in enumerate(events):
                for record in e['records']:
                    facts.append(dict(record, location=e['location'], time=e['time'], event_index=ei))
                offsets.append(len(facts))
            scene = dict(public=public, options=options, nodes=nodes, events=events, facts=facts, offsets=offsets)
            self.scenes.append(scene)
            object_locations = {}
            for p in range(len(events)):
                if p:
                    event = events[p - 1]
                    for record in event['records']:
                        object_locations.setdefault(record['description'], set()).add(event['location'])
                rule = rule_targets(public, p, prior)
                self.examples.append(dict(scene=si, prefix=p, rule=rule,
                    groups=history_groups(events[:p], rule['query'].subject,
                        (object_locations, any(len(v) > 1 for v in object_locations.values())))))
        self._prepare_semantics()

    def _prepare_semantics(self):
        stage, cfg = self.stage, self.cfg
        self.use_category = stage in ('p4_category', 'p4_t5', 'p4_layout')
        self.use_t5 = stage in ('p4_t5', 'p4_layout')
        self.use_layout = stage == 'p4_layout'
        if not self.use_category:
            return
        for scene in self.scenes:
            facts, nodes = scene['facts'], scene['nodes']
            scene['fact_category'] = torch.stack([identity_code('category', f['category'], cfg['category_dim']) for f in facts]) if facts else torch.empty(0, cfg['category_dim'])
            scene['location_category'] = torch.stack([identity_code('category', nodes[c]['category'], cfg['category_dim']) for c in scene['options']])
            if self.use_t5:
                objects = [f"{f['description']} {f['label']} {f['category']}" for f in facts]
                locs = [f"{nodes[c]['description']} {nodes[c]['label']} {nodes[c]['category']}" for c in scene['options']]
                scene['fact_semantic'] = self.encoder.pool(objects).cpu() if objects else torch.empty(0, self.encoder.dimension)
                scene['location_semantic'] = self.encoder.pool(locs).cpu()
            if self.use_layout:
                scene['location_layout'] = self.encoder.pool([layout_text(scene['public']['context'], c) for c in scene['options']]).cpu()
        for ex in self.examples:
            q = ex['rule']['query']
            ex['query_category'] = identity_code('category', q.subject_category, cfg['category_dim'])
            if self.use_t5:
                ex['query_semantic'] = self.encoder.pool([f'{q.subject} {q.subject_label} {q.subject_category}'])[0].cpu()

    def __len__(self):
        return len(self.examples)

    def item(self, index, *, rename=False, permutation=False, intervention='normal', rng=None):
        rng = rng or random.Random(0)
        ex = self.examples[index]
        si, p, rule = ex['scene'], ex['prefix'], ex['rule']
        scene = self.scenes[si]
        options = scene['options']
        names = options.copy()
        if rename:
            rng.shuffle(names)
        mapping = dict(zip(options, names))
        order = list(range(len(options)))
        if permutation:
            rng.shuffle(order)
        candidates = [options[i] for i in order]
        codes = torch.stack([identity_code('location', mapping[c], self.cfg['reference_dim']) for c in options])
        inputs = dict(candidates=codes[order], prior=torch.tensor(rule['prior_scores'])[order],
                      candidate_mask=torch.ones(len(order), dtype=torch.bool))
        target = torch.tensor([c in rule['positives'] for c in candidates])
        meta = dict(index=index, scene=scene['public']['seed'], prefix=p, source=rule['source'],
                    candidates=candidates, groups=ex['groups'], positives=list(rule['positives']))
        if self.stage in ('p1_tiny', 'p2_reference'):
            # P1/P2 deliberately receive an oracle-selected legal rule reference.
            # This field is NEVER constructed for P3/P4.
            chosen = rule['canonical_winner']
            inputs['oracle'] = codes[options.index(chosen)]
            return inputs, target, meta
        evidence_scene = self.scenes[(si + 1) % len(self.scenes)] if intervention == 'other_scene' else scene
        facts = evidence_scene['facts'][:evidence_scene['offsets'][min(p, len(evidence_scene['events']))]]
        if intervention == 'zero':
            facts = []
        if intervention == 'paired':
            destination, latest_time = paired_destination(scene, p, rule['query'].subject)
            facts = [dict(f, location=destination) if f['description'] == rule['query'].subject and f['time'] == latest_time else f for f in facts]
            target = torch.tensor([c == destination for c in candidates])
            meta.update(positives=[destination], counterfactual_destination=destination)
        if self.cfg.get('hard_prefix_routing', False):
            # Recompute from the actual (possibly intervened) prefix, never
            # from a target/source label or the original, unswapped history.
            inputs['route_seen'] = torch.tensor(any(
                f['description'] == rule['query'].subject for f in facts), dtype=torch.bool)
        # Foreign public IDs keep their native meanings; no relabeling to the answer.
        fact_codes = torch.stack([identity_code('location', mapping.get(f['location'], f['location']), self.cfg['reference_dim']) for f in facts]) if facts else torch.empty(0, self.cfg['reference_dim'])
        fact_objects = torch.stack([identity_code('object', f['description'], self.cfg['object_dim']) for f in facts]) if facts else torch.empty(0, self.cfg['object_dim'])
        inputs.update(query=identity_code('object', rule['query'].subject, self.cfg['object_dim']),
                      event_objects=fact_objects, event_locations=fact_codes,
                      age=torch.tensor([(f['time'] - rule['query'].time) / max(1., rule['query'].time) for f in facts]),
                      event_mask=torch.ones(len(facts), dtype=torch.bool))
        for name in ('category', 'semantic'):
            if (name == 'category' and self.use_category) or (name == 'semantic' and self.use_t5):
                inputs['query_' + name] = ex['query_' + name]
                inputs['event_' + name] = evidence_scene['fact_' + name][:len(facts)]
                inputs['candidate_' + name] = scene['location_' + name][order]
        if self.use_layout:
            inputs['candidate_layout'] = scene['location_layout'][order]
        # Candidate-derived features are gathered by public reference, not label.
        for name in ('category', 'semantic', 'layout'):
            if 'candidate_' + name in inputs:
                source_features = evidence_scene['location_' + name]
                lookup = {c: j for j, c in enumerate(evidence_scene['options'])}
                inputs['event_location_' + name] = torch.stack([source_features[lookup[f['location']]] for f in facts]) if facts else source_features[:0]
        if intervention == 'shuffle':
            rows = list(range(len(facts)))
            rng.shuffle(rows)
            for key in list(inputs):
                if key.startswith('event_') or key == 'age':
                    inputs[key] = inputs[key][rows]
        return inputs, target, meta


def collate(items, device):
    """Padding masks participate in both attention and the listwise denominator."""
    features, targets, metadata = zip(*items)
    max_c = max(len(x['candidates']) for x in features)
    max_e = max(1, max((len(x.get('event_mask', [])) for x in features)))
    batch = {}
    for key in features[0]:
        parts = []
        for x in features:
            value = x[key]
            length = max_c if key.startswith('candidate') or key == 'prior' else max_e if key.startswith('event_') or key == 'age' else None
            if length is not None:
                padded = value.new_zeros((length,) + value.shape[1:])
                padded[:len(value)] = value
                value = padded
            parts.append(value)
        batch[key] = torch.stack(parts).to(device)
    positives = torch.zeros(len(targets), max_c, dtype=torch.bool, device=device)
    for i, target in enumerate(targets):
        positives[i, :len(target)] = target.to(device)
    return batch, positives, list(metadata)


def paired_destination(scene, prefix, subject):
    seen = seen_locations(scene['events'][:prefix], subject)
    if not seen:
        raise ValueError('Paired latest fact requires an actual sighting')
    latest = max(seen)
    destination = next((c for c in scene['options'] if c not in seen[latest]), None)
    if destination is None:
        raise ValueError('No different candidate for a latest-fact pair')
    return destination, latest
