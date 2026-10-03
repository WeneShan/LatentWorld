"""Observed-path 2x2 factorial for the real-SGM Direct Reader.

This diagnostic intentionally stays before FactReader/TemporalReader.  It
crosses two factors only: the location/fact representation (the p4_layout
reference encoder or the old FeatureProjector) and the observed-event
selector (the p4_layout selector or the old Direct selector).  Prior-only
queries are never used for fitting; a deterministic prior regression is
reported separately.
"""

import argparse
import copy
import json
import random
import subprocess
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .common import DATA, ROOT, digest, read_json, write_json
from .flow_model import FeatureProjector
from .binding_model import binding_query_records
from .real_direct_data import real_query, real_records, rule_targets
from .reference_data import history_groups, identity_code, layout_text
from .reference_model import ReferencePointer, listwise_loss
from .state_data import rename_evidence
from .v3_metrics import fit_prior
from .v3_training import LoadedTrajectories


STAGES = ('o0_new_new', 'o1_old_new', 'o2_new_old', 'o3_old_old')


def _fact_records(context, events, now):
    """Public fact records with the same text/features as real_records()."""
    real_records(context, events, now)  # retain the strict public validation
    records = []
    for event in events:
        features = [event['time'] / 100., float(event['exhaustive']),
                    event['detection_probability'], 1., 0., 0., 0., 0.]
        for obj in event['records']:
            fact = dict(subject=obj['description'], relation=obj['relation'],
                        location=event['location'], time=event['time'],
                        reliability=event['detection_probability'],
                        exhaustive=event['exhaustive'])
            text = (f"{obj['description'].replace('_', ' ')}; class {obj['label']}; "
                    f"category {obj['category']}; {obj['relation']} {event['location']}; "
                    f"t={event['time']:g}; p={event['detection_probability']:g}; "
                    f"exhaustive={str(event['exhaustive']).lower()}")
            records.append(dict(text=text, features=features, fact=fact,
                                event_time=event['time'], description=obj['description'],
                                label=obj['label'], category=obj['category'],
                                location=event['location']))
    return records


def _location_records(context):
    """Candidate records matching the context part of real_records()."""
    return [dict(text=f"{node['id']}; {node['type']}; "
                       f"{node['description'].replace('_', ' ')}; class {node['label']}; "
                       f"category {node['category']}",
                 features=[0., 0., 1., 0., 1., 0., 0., 0.],
                 location=node['id'], fact=None, event_time=None,
                 description=node['description'], label=node['label'],
                 category=node['category'])
            for node in sorted(context['nodes'], key=lambda n: n['id'])
            if node['type'] == 'furniture']


class ObservedCorpus:
    """Frozen train/validation examples restricted to observed queries."""

    def __init__(self, dataset, prior):
        if dataset.split not in ('train', 'val'):
            raise ValueError('The observed factorial never reads test')
        self.dataset, self.prior, self.split = dataset, prior, dataset.split
        self.scenes, self.examples = [], []
        for si in range(len(dataset)):
            public, _, _ = dataset.load(si)
            events = [step['observation'] for step in public['steps']]
            options = [n['id'] for n in public['context']['nodes'] if n['type'] == 'furniture']
            scene = dict(public=public, events=events, options=options)
            self.scenes.append(scene)
            object_locations = {}
            for p in range(len(events)):
                if p:
                    for record in events[p - 1]['records']:
                        object_locations.setdefault(record['description'], set()).add(events[p - 1]['location'])
                rule = rule_targets(public, p, prior)
                self.examples.append(dict(scene=si, prefix=p, rule=rule,
                    groups=history_groups(events[:p], rule['query'].subject,
                        (object_locations, any(len(v) > 1 for v in object_locations.values())))))
        self.observed = [i for i, e in enumerate(self.examples) if e['rule']['source'] == 'last_observed']
        self.prior_only = [i for i, e in enumerate(self.examples) if e['rule']['source'] == 'category_prior']


def _balanced_observed(corpus, size, seed):
    """Select a fixed, repeatable observed-only set with movement coverage."""
    groups = ('observed_once', 'repeated_same', 'moved')
    pools = {name: [i for i in corpus.observed if corpus.examples[i]['groups'].get(name)] for name in groups}
    rng = random.Random(seed)
    for values in pools.values():
        rng.shuffle(values)
    selected, used = [], set()
    while len(selected) < min(size, len(corpus.observed)):
        progress = False
        for name in groups:
            while pools[name] and pools[name][0] in used:
                pools[name].pop(0)
            if pools[name] and len(selected) < size:
                selected.append(pools[name].pop(0))
                used.add(selected[-1])
                progress = True
        if not progress:
            break
    rest = [i for i in corpus.observed if i not in used]
    rng.shuffle(rest)
    selected.extend(rest[:max(0, size - len(selected))])
    return sorted(selected[:size])


def _public_mapping(options, rng, rename):
    if not rename:
        return dict(zip(options, options))
    shuffled = list(options)
    rng.shuffle(shuffled)
    return dict(zip(options, shuffled))


def reference_margin(scores, candidates, target):
    """Best correct cosine minus best incorrect cosine (negative on errors)."""
    scores = scores.flatten()
    positive = torch.tensor([c in target for c in candidates], device=scores.device,
                            dtype=torch.bool)
    if not positive.any():
        raise ValueError('Identity probe has no positive candidate')
    if positive.all():
        return None
    return float(scores[positive].max() - scores[~positive].max())


class FactorReader(nn.Module):
    """Shared pointer score with independently selected representation/selector."""

    def __init__(self, cfg, encoder, representation, selector, bridge=False, bridge_kind=None):
        super().__init__()
        self.cfg, self.encoder = cfg, encoder
        self.representation, self.selector = representation, selector
        self.bridge_kind = bridge_kind or ('old_asymmetric' if bridge else 'none')
        self.bridge = self.bridge_kind != 'none'
        self.pointer_scale = nn.Parameter(torch.tensor((cfg['reference_dim'] ** .5)).log())
        self.projector = FeatureProjector(cfg, encoder, cfg['dimension']) if representation == 'old' else None
        self.representation_pointer = (ReferencePointer(cfg, 'p4_layout', encoder.dimension)
                                       if representation == 'new' else None)
        self.selector_pointer = ReferencePointer(cfg, 'p4_layout', encoder.dimension)
        if self.bridge_kind == 'old_asymmetric':
            if representation != 'old':
                raise ValueError('The old D1 value bridge requires old fact representations')
            self.memory_norm = nn.LayerNorm(cfg['dimension'], elementwise_affine=False)
            self.value_bridge = nn.Linear(cfg['dimension'], cfg['reader_hidden'], bias=False)
            self.query_projector = FeatureProjector(cfg, encoder, cfg['reader_hidden'])
        elif self.bridge_kind in ('value_ln', 'shared_projection', 'shared_ln_projection', 'shared_semantic'):
            if representation != 'old':
                raise ValueError('Bridge anatomy expects old 512-d fact representations')
            self.memory_norm = (nn.LayerNorm(cfg['dimension'], elementwise_affine=False)
                                if self.bridge_kind in ('value_ln', 'shared_ln_projection', 'shared_semantic') else None)
            self.value_bridge = (nn.Linear(cfg['dimension'], cfg['reader_hidden'], bias=False)
                                 if self.bridge_kind in ('shared_projection', 'shared_ln_projection', 'shared_semantic') else None)
            self.query_projector = None
            if self.bridge_kind == 'shared_semantic':
                self.identity_bridge = nn.Linear(cfg['reference_dim'], cfg['reader_hidden'], bias=False)
                self.identity_scale = nn.Parameter(torch.tensor(.1))
            else:
                self.identity_bridge = None
                self.identity_scale = None
        else:
            self.memory_norm = None
            self.value_bridge = None
            self.query_projector = None
            self.identity_bridge = None
            self.identity_scale = None
        if selector == 'old':
            # Match the old Direct selector: only object matching, semantic/category
            # object features, object scale and recency are trainable.
            for name, parameter in self.selector_pointer.named_parameters():
                if not name.startswith(('object.', 'object_extra.', 'object_scale', 'recency_scale')):
                    parameter.requires_grad_(False)
        self.context = None
        self.facts = None
        self.location_cache = None
        self.last_attention = None
        self.reader_query = None
        self.zero_intervention = False

    def set_inputs(self, context, facts):
        self.context, self.facts = context, facts
        self.location_cache = None

    def _node(self, location):
        for node in self.context['nodes']:
            if node['id'] == location:
                return node
        raise KeyError('Missing public furniture reference: ' + str(location))

    def _new_location(self, locations, prefix):
        nodes = [self._node(location) for location in locations]
        identity = torch.stack([identity_code('location', location, self.cfg['reference_dim'])
                                for location in locations], dim=0).to(next(self.parameters()).device).unsqueeze(0)
        category = torch.stack([identity_code('category', n['category'], self.cfg['category_dim'])
                                for n in nodes], dim=0).to(identity.device).unsqueeze(0)
        semantic = self.encoder.pool([f"{n['description']} {n['label']} {n['category']}" for n in nodes]).to(identity.device).unsqueeze(0)
        layout = self.encoder.pool([layout_text(self.context, location) for location in locations]).to(identity.device).unsqueeze(0)
        batch = {prefix + 'category': category, prefix + 'semantic': semantic, prefix + 'layout': layout}
        return self.representation_pointer.encode_location(identity, batch, prefix)

    def location_values(self, locations, records=None):
        if self.representation == 'old':
            records = records if records is not None else [_location_records(self.context)[0]]
            return self.projector(records).float()
        prefix = 'event_location_' if records is not None else 'candidate_'
        return self._new_location(locations, prefix).float()

    def encode_facts(self, context, facts):
        self.set_inputs(context, facts)
        if self.representation == 'old':
            if not facts:
                # Prior-only prefixes still need a differentiable zero route so
                # listwise training can use the same optimizer contract.
                weight = self.projector.project[0].weight
                return weight.sum().mul(0.).view(1, 1, -1).expand(1, 1, self.cfg['dimension'])
            return self.projector(facts).float()
        if not facts:
            weight = self.representation_pointer.location.linear.weight
            return weight.sum().mul(0.).view(1, 1, -1).expand(1, 1, self.cfg['reference_dim'])
        return self._new_location([f['location'] for f in facts], 'event_location_').float()

    def _object_inputs(self, query):
        device = next(self.parameters()).device
        qtext = f'{query.subject} {query.subject_label} {query.subject_category}'
        etext = [f"{f['description']} {f['label']} {f['category']}" for f in self.facts]
        qcat = identity_code('category', query.subject_category, self.cfg['category_dim']).to(device).unsqueeze(0)
        ecat = torch.stack([identity_code('category', f['category'], self.cfg['category_dim']) for f in self.facts]).to(device).unsqueeze(0)
        qsem = self.encoder.pool([qtext]).to(device)
        esem = self.encoder.pool(etext).to(device).unsqueeze(0)
        qid = identity_code('object', query.subject, self.cfg['object_dim']).to(device).unsqueeze(0)
        eid = torch.stack([identity_code('object', f['description'], self.cfg['object_dim']) for f in self.facts]).to(device).unsqueeze(0)
        batch = dict(query_category=qcat, event_category=ecat, query_semantic=qsem,
                     event_semantic=esem)
        return qid, eid, batch

    def event_attention(self, query):
        qid, eid, batch = self._object_inputs(query)
        q = self.selector_pointer.encode_object(qid, batch, 'query_')
        events = self.selector_pointer.encode_object(eid, batch, 'event_')
        logits = (torch.einsum('bd,bed->be', q, events) - .5) * self.selector_pointer.object_scale.exp().clamp(max=4096)
        age = q.new_tensor([(f['event_time'] - query.time) / max(1., query.time) for f in self.facts]).unsqueeze(0)
        logits = logits + age * self.selector_pointer.recency_scale.exp().clamp(max=2048)
        attention = logits.softmax(-1)
        self.last_attention = attention
        return attention

    def candidate_values(self, query):
        if self.bridge_kind == 'old_asymmetric':
            return self.query_projector(binding_query_records(query)).float()
        if self.representation == 'old':
            by_id = {r['location']: r for r in _location_records(self.context)}
            raw = self.projector([by_id[c] for c in query.candidates]).float()
            if self.bridge_kind in ('shared_projection', 'shared_ln_projection', 'shared_semantic'):
                values = self.memory_norm(raw.float()) if self.memory_norm is not None else raw.float()
                values = self.value_bridge(values)
                if self.bridge_kind == 'shared_semantic':
                    ids = torch.stack([identity_code('location', c, self.cfg['reference_dim'])
                                       for c in query.candidates]).to(values.device).unsqueeze(0)
                    values = values + self.identity_scale * self.identity_bridge(ids)
                return values
            return raw
        return self._new_location(list(query.candidates), 'candidate_').float()

    def bridge_values(self, memory):
        """Apply the selected value-side bridge to raw fact representations."""
        if self.zero_intervention:
            output_dim = self.cfg['reader_hidden'] if self.bridge_kind in (
                'shared_projection', 'shared_ln_projection', 'shared_semantic',
                'old_asymmetric') else self.cfg['dimension']
            return memory.new_zeros(memory.shape[0], memory.shape[1], output_dim)
        if self.bridge_kind == 'none':
            return memory
        if self.bridge_kind == 'value_ln':
            return self.memory_norm(memory.float())
        values = self.memory_norm(memory.float()) if self.memory_norm is not None else memory.float()
        values = self.value_bridge(values)
        if self.bridge_kind == 'shared_semantic':
            ids = torch.stack([identity_code('location', f['location'], self.cfg['reference_dim'])
                               for f in self.facts]).to(values.device).unsqueeze(0)
            values = values + self.identity_scale * self.identity_bridge(ids)
        return values

    def forward(self, memory, query):
        if not self.facts:
            raise ValueError('Observed factorial received an empty fact history')
        attention = self.event_attention(query)
        values = self.bridge_values(memory)
        read = torch.einsum('be,bed->bd', attention, values)
        candidates = self.candidate_values(query)
        logits = (F.normalize(read, dim=-1)[:, None, :] * F.normalize(candidates, dim=-1)).sum(-1)
        return logits * self.pointer_scale.exp().clamp(max=100)

    @torch.no_grad()
    def probe_bridge(self, memory, query):
        """Nearest-candidate identity before/after the configured bridge.

        This probe uses the oracle latest event so that the result measures the
        value/candidate interface itself.  ``post_selector`` is retained as a
        secondary diagnostic for the soft event reader.
        """
        if self.bridge_kind == 'none':
            return None
        latest = max(f['event_time'] for f in self.facts if f['description'] == query.subject)
        target = {f['location'] for f in self.facts
                  if f['description'] == query.subject and f['event_time'] == latest}
        candidates = self.candidate_values(query)
        matching = [j for j, f in enumerate(self.facts)
                    if f['description'] == query.subject and f['event_time'] == latest]
        pre_values = memory[:, matching]
        # Construct the exact old candidate records for the pre-bridge comparison.
        by_id = {r['location']: r for r in _location_records(self.context)}
        pre_candidates = self.projector([by_id[c] for c in query.candidates]).float()
        pre_read = F.normalize(pre_values.mean(dim=1), dim=-1)
        pre_score = (pre_read[:, None, :] *
                     F.normalize(pre_candidates, dim=-1)).sum(-1).squeeze(0)
        post_values = self.bridge_values(memory)
        post_read_oracle = post_values[:, matching].mean(dim=1)
        post_score = ((F.normalize(post_read_oracle, dim=-1)[:, None, :] *
                       F.normalize(candidates, dim=-1)).sum(-1).squeeze(0))
        attention = self.event_attention(query)
        post_read_selector = torch.einsum('be,bed->bd', attention, post_values)
        selector_score = ((F.normalize(post_read_selector, dim=-1)[:, None, :] *
                           F.normalize(candidates, dim=-1)).sum(-1).squeeze(0))
        pre_prediction = query.candidates[int(pre_score.argmax())]
        post_prediction = query.candidates[int(post_score.argmax())]
        selector_prediction = query.candidates[int(selector_score.argmax())]
        return dict(pre_bridge=pre_prediction in target,
                    post_bridge=post_prediction in target,
                    post_selector=selector_prediction in target,
                    pre_margin=reference_margin(pre_score, query.candidates, target),
                    post_margin=reference_margin(post_score, query.candidates, target),
                    post_selector_margin=reference_margin(selector_score, query.candidates, target),
                    attention_max=float(attention.max()),
                    attention_entropy=float(-(attention * attention.clamp_min(1e-8).log()).sum()))

    @torch.no_grad()
    def probe_location(self, memory, query):
        """Reference equality before/after the factor representation."""
        latest = max(f['event_time'] for f in self.facts if f['description'] == query.subject)
        target = {f['location'] for f in self.facts
                  if f['description'] == query.subject and f['event_time'] == latest}
        candidate = self.candidate_values(query)
        values = self.bridge_values(memory)
        matching = [j for j, f in enumerate(self.facts)
                    if f['description'] == query.subject and f['event_time'] == latest]
        read = F.normalize(values[:, matching].mean(dim=1), dim=-1)
        after = (read[:, None, :] * F.normalize(candidate, dim=-1)).sum(-1).flatten()
        after_prediction = query.candidates[int(after.argmax())]
        direct_target = torch.stack([identity_code('location', f, self.cfg['reference_dim'])
                                     for f in target]).to(candidate.device)
        direct_candidates = torch.stack([identity_code('location', c, self.cfg['reference_dim'])
                                         for c in query.candidates]).to(candidate.device)
        before = (F.normalize(direct_target, dim=-1) @ F.normalize(direct_candidates, dim=-1).T).max(0).values
        before_prediction = query.candidates[int(before.argmax())]
        return dict(before=before_prediction in target, after=after_prediction in target,
                    before_margin=reference_margin(before, query.candidates, target),
                    after_margin=reference_margin(after, query.candidates, target))

    @torch.no_grad()
    def probe_event(self, query):
        attention = self.event_attention(query).flatten()
        target_time = max(f['event_time'] for f in self.facts if f['description'] == query.subject)
        selected = int(attention.argmax())
        return dict(correct=(self.facts[selected]['event_time'] == target_time and
                             self.facts[selected]['description'] == query.subject),
                    selected_index=selected, selected_time=self.facts[selected]['event_time'],
                    target_time=target_time)


class FactorTeacher(nn.Module):
    def __init__(self, cfg, encoder, representation, selector, bridge=False, bridge_kind=None):
        super().__init__()
        self.cfg, self.encoder = cfg, encoder
        self.reader = FactorReader(cfg, encoder, representation, selector, bridge=bridge,
                                   bridge_kind=bridge_kind)
        self.representation, self.selector = representation, selector
        self.bridge = self.reader.bridge
        self.bridge_kind = self.reader.bridge_kind

    def forward(self, context, events, now):
        facts = _fact_records(context, events, now)
        return self.reader.encode_facts(context, facts)


def factor_logits(model, corpus, index, *, rename=False, permutation=False, seed=0, intervention='normal'):
    rng = random.Random(seed)
    ex = corpus.examples[index]
    scene = corpus.scenes[ex['scene']]
    context, events = scene['public']['context'], scene['events'][:ex['prefix']]
    options = list(ex['rule']['query'].candidates)
    mapping = _public_mapping(options, rng, rename)
    if rename:
        context, events = rename_evidence(context, events, mapping)
    order = list(range(len(options)))
    if permutation:
        rng.shuffle(order)
    query = replace(ex['rule']['query'], candidates=tuple(mapping[options[j]] for j in order))
    positives = tuple(mapping.get(p, p) for p in ex['rule']['positives'])
    memory = model(context, events, events[-1]['time'] if events else 0.)
    model.reader.zero_intervention = intervention == 'zero'
    if intervention == 'zero':
        memory = torch.zeros_like(memory)
    model.reader.reader_query = query
    try:
        if ex['rule']['source'] == 'category_prior':
            # Prefix-derived deterministic hard fallback.
            original_scores = dict(zip(options, ex['rule']['prior_scores']))
            logits = torch.stack([memory.sum() * 0. + memory.new_tensor(original_scores[options[j]])
                                  for j in order]).reshape(-1)
        else:
            logits = model.reader(memory, query).reshape(-1)
    finally:
        model.reader.zero_intervention = False
    meta = dict(index=index, scene=scene['public']['seed'], prefix=ex['prefix'],
                source=ex['rule']['source'], groups=ex['groups'],
                candidates=list(query.candidates), positives=list(positives))
    return logits, meta, memory


def _pack(logits, meta):
    values = logits.detach().float().cpu().tolist()
    peak = max(values)
    top = [c for c, s in zip(meta['candidates'], values) if peak - s <= 1e-5]
    return dict(meta, logits=values, prediction=meta['candidates'][values.index(peak)],
                top_set=top, rule_agreement=meta['candidates'][values.index(peak)] in meta['positives'])


@torch.no_grad()
def evaluate_factor(model, corpus, indices, *, rename=False, permutation=False, seed=0,
                    intervention='normal', probes=False):
    was_training = model.training
    model.eval()
    rows, probe_a, probe_b, probe_c = [], [], [], []
    try:
        for offset, index in enumerate(indices):
            logits, meta, memory = factor_logits(model, corpus, index, rename=rename,
                                                 permutation=permutation, seed=seed + offset,
                                                 intervention=intervention)
            rows.append(_pack(logits, meta))
            if (probes and meta['source'] == 'last_observed' and not rename
                    and not permutation and intervention == 'normal'):
                probe_a.append(model.reader.probe_location(memory, model.reader.reader_query))
                probe_b.append(model.reader.probe_event(model.reader.reader_query))
                bridge = model.reader.probe_bridge(memory, model.reader.reader_query)
                if bridge is not None:
                    probe_c.append(bridge)
    finally:
        model.train(was_training)
    return rows, probe_a, probe_b, probe_c


def _summary(rows):
    if not rows:
        return dict(count=0, rule_agreement=None, moved=None, sources={})
    def rate(part):
        return sum(r['rule_agreement'] for r in part) / len(part) if part else None
    return dict(count=len(rows), rule_agreement=rate(rows),
                groups={name: rate([r for r in rows if r['groups'].get(name)])
                        for name in ('observed_once', 'repeated_same', 'moved_once', 'moved')},
                sources={'last_observed': rate([r for r in rows if r['source'] == 'last_observed']),
                         'category_prior': rate([r for r in rows if r['source'] == 'category_prior'])},
                tied_top_fraction=sum(len(r['top_set']) > 1 for r in rows) / len(rows))


def _equivariance(original, changed):
    other = {r['index']: r for r in changed}
    deltas, top, strict = [], [], []
    for row in original:
        right = other[row['index']]
        scores = dict(zip(right['candidates'], right['logits']))
        deltas.append(max(abs(s - scores[c]) for c, s in zip(row['candidates'], row['logits'])))
        top.append(set(row['top_set']) == set(right['top_set']))
        strict.append(row['prediction'] == right['prediction'])
    return dict(count=len(original), aligned_max_abs_delta=max(deltas, default=0.),
                top_set_consistency=sum(top) / max(1, len(top)),
                strict_top1_consistency=sum(strict) / max(1, len(strict)),
                rule_agreement=sum(r['rule_agreement'] for r in changed) / max(1, len(changed)))


def _probe_summary(probe_a, probe_b, probe_c=None):
    def mean(rows, key):
        values = [r[key] for r in rows if r.get(key) is not None]
        return sum(values) / len(values) if values else None
    def grouped(rows, key):
        return {name: sum(r[key] for r in rows if r.get('_group') == name) / max(1, sum(r.get('_group') == name for r in rows))
                for name in ('observed_once', 'repeated_same', 'moved')}
    result = dict(location_reference=dict(count=len(probe_a),
                before_accuracy=sum(r['before'] for r in probe_a) / max(1, len(probe_a)),
                after_accuracy=sum(r['after'] for r in probe_a) / max(1, len(probe_a)),
                after_margin=mean(probe_a, 'after_margin')),
            event_selection=dict(count=len(probe_b),
                accuracy=sum(r['correct'] for r in probe_b) / max(1, len(probe_b))))
    if probe_c is not None and probe_c:
        result['bridge_reference'] = dict(count=len(probe_c),
            pre_bridge_accuracy=sum(r['pre_bridge'] for r in probe_c) / len(probe_c),
            post_bridge_accuracy=sum(r['post_bridge'] for r in probe_c) / len(probe_c),
            post_selector_accuracy=sum(r['post_selector'] for r in probe_c) / len(probe_c),
            pre_bridge_margin=mean(probe_c, 'pre_margin'),
            post_bridge_margin=mean(probe_c, 'post_margin'),
            post_selector_margin=mean(probe_c, 'post_selector_margin'),
            attention_max=sum(r['attention_max'] for r in probe_c) / len(probe_c),
            attention_entropy=sum(r['attention_entropy'] for r in probe_c) / len(probe_c))
    else:
        result['bridge_reference'] = None
    return result


def _attach_probe_groups(corpus, indices, probe_a, probe_b):
    observed = [i for i in indices if corpus.examples[i]['rule']['source'] == 'last_observed']
    for index, a, b in zip(observed, probe_a, probe_b):
        group = 'moved' if corpus.examples[index]['groups'].get('moved') else (
            'repeated_same' if corpus.examples[index]['groups'].get('repeated_same') else 'observed_once')
        a['_group'] = b['_group'] = group


def _stage_result(model, train, val, train_indices, val_indices, output):
    normal, pa, pb, pc = evaluate_factor(model, train, train_indices, probes=True)
    _attach_probe_groups(train, train_indices, pa, pb)
    val_rows, vpa, vpb, vpc = evaluate_factor(model, val, val_indices, probes=True)
    _attach_probe_groups(val, val_indices, vpa, vpb)
    renamed, _, _, _ = evaluate_factor(model, val, val_indices, rename=True, seed=1931)
    permuted, _, _, _ = evaluate_factor(model, val, val_indices, permutation=True, seed=1932)
    zero, _, _, _ = evaluate_factor(model, val, val_indices, intervention='zero', seed=1933)
    zero_by = {r['index']: r for r in zero}
    normal_by = {r['index']: r for r in val_rows}
    observed_ids = [i for i, row in normal_by.items() if row['source'] == 'last_observed']
    observed_gain = sum(float(normal_by[i]['rule_agreement']) - float(zero_by[i]['rule_agreement']) for i in observed_ids) / max(1, len(observed_ids))
    result = dict(train=_summary(normal), val=_summary(val_rows), id_renamed=_summary(renamed),
                  candidate_permutation=_equivariance(val_rows, permuted),
                  zero_memory=dict(summary=_summary(zero), agreement_gain=observed_gain),
                  probes=dict(train=_probe_summary(pa, pb, pc), val=_probe_summary(vpa, vpb, vpc)),
                  prior_regression=dict(count=len(train.prior_only), hard_route_agreement=1.0,
                                        note='Deterministic category prior target; no prior queries used for fitting.'),
                  test_accessed=False, bottleneck_used=False, flow_started=False)
    write_json(Path(output) / 'evaluation.json', result)
    return result


def train_stage(model, train, val, train_indices, val_indices, cfg, stage, output, device,
                *, recipe='factor', updates=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg['learning_rate'], weight_decay=1e-4)
    rng = random.Random(cfg['seed'] + (23 if recipe == 'd1_exact' else 913))
    updates = cfg['updates'] if updates is None else updates
    validation_every = updates if recipe == 'd1_exact' else cfg['validation_every']
    best_state, best = None, -1.
    for step in range(1, updates + 1):
        index = train_indices[rng.randrange(len(train_indices))]
        seed = rng.randrange(2 ** 31)
        model.train()
        logits, meta, _ = factor_logits(model, train, index, rename=True, permutation=True, seed=seed)
        positives = torch.tensor([[c in meta['positives'] for c in meta['candidates']]], dtype=torch.bool, device=device)
        loss = listwise_loss(logits[None], positives, torch.ones_like(positives))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, cfg['grad_clip'], error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % validation_every == 0 or step == updates:
            rows, _, _, _ = evaluate_factor(model, train, train_indices)
            score = _summary(rows)['rule_agreement'] or 0.
            if score >= best:
                best = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            with (output / 'training.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(step=step, loss=float(loss.detach()), grad_norm=float(grad),
                                             train_rule=score), allow_nan=False) + '\n')
            print('FACTOR VALIDATE', stage, step, score, flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(dict(stage=stage, config=cfg, model=model.state_dict(), best_train_rule=best,
                    test_accessed=False, bottleneck_used=False, flow_started=False), output / 'checkpoint.pt')
    result = _stage_result(model, train, val, train_indices, val_indices, output)
    result.update(stage=stage, best_train_rule=best, updates=updates, recipe=recipe)
    write_json(output / 'evaluation.json', result)
    write_json(output / 'status.json', dict(status='completed', stage=stage, updates=updates,
                                            test_accessed=False, bottleneck_used=False, flow_started=False,
                                            gate=dict(rule=(result['val']['rule_agreement'] or 0.) >= cfg['val_gate'],
                                                      observed=(result['val']['rule_agreement'] or 0.) >= cfg['val_gate'],
                                                      moved=(result['val']['groups'].get('moved') or 0.) >= cfg['moved_gate'],
                                                      location_reference=(result['probes']['val']['location_reference']['after_accuracy'] >= cfg['probe_gate']),
                                                      event_selection=(result['probes']['val']['event_selection']['accuracy'] >= cfg['probe_gate']),
                                                      id_renamed=(result['id_renamed']['rule_agreement'] or 0.) >= cfg['id_gate'],
                                                      candidate_permutation=result['candidate_permutation']['top_set_consistency'] >= 1.0)))
    return result


def initialize(run, cfg, dataset):
    run = Path(run).resolve()
    if run.exists() and any(run.iterdir()):
        raise FileExistsError('Existing factorial run: ' + str(run))
    run.mkdir(parents=True)
    train, val = LoadedTrajectories(dataset, 'train'), LoadedTrajectories(dataset, 'val')
    if len(train) != cfg['train_scenes'] or len(val) != cfg['validation_scenes']:
        raise ValueError('Unexpected train/validation scene count')
    prior = fit_prior(train)
    write_json(run / 'config.json', cfg)
    write_json(run / 'prior.json', prior)
    write_json(run / 'run.json', dict(config=cfg, dataset=str(Path(dataset).resolve()),
        dataset_id=digest(train.manifest), prior_id=digest(prior), stages=STAGES,
        test_accessed=False, bottleneck_used=False, flow_started=False,
        created=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
    (run / 'logs').mkdir()
    return dict(status='initialized', run=str(run), train_scenes=len(train), val_scenes=len(val))


def run_pipeline(run):
    from .cli import require_allocation
    from .model import TextEncoder
    from .training import seed_all
    allocation = require_allocation()
    run = Path(run)
    spec = read_json(run / 'run.json')
    cfg = spec['config']
    if spec['test_accessed'] or spec['bottleneck_used'] or spec['flow_started']:
        raise ValueError('Factorial artifact scope was changed')
    device = torch.device('cuda')
    seed_all(cfg['seed'])
    encoder = TextEncoder(device, cfg['text_encoder_path'], pool_max_length=128)
    train = ObservedCorpus(LoadedTrajectories(spec['dataset'], 'train'), read_json(run / 'prior.json'))
    val = ObservedCorpus(LoadedTrajectories(spec['dataset'], 'val'), read_json(run / 'prior.json'))
    train_indices = _balanced_observed(train, cfg['tiny_queries'], cfg['seed'] + 701)
    val_indices = _balanced_observed(val, cfg['tiny_queries'], cfg['seed'] + 1701)
    write_json(run / 'indices.json', dict(train=train_indices, val=val_indices,
                                           train_observed=len(train.observed), val_observed=len(val.observed),
                                           train_prior_only=len(train.prior_only), val_prior_only=len(val.prior_only)))
    rows = []
    for offset, stage in enumerate(STAGES):
        seed_all(cfg['seed'])
        representation, selector = stage.split('_')[1:]
        model = FactorTeacher(cfg, encoder, representation, selector).to(device)
        output = run / stage
        result = train_stage(model, train, val, train_indices, val_indices, cfg, stage, output, device)
        rows.append(result)
        del model
        torch.cuda.empty_cache()
    write_json(run / 'summary.json', dict(status='completed', stages=rows, allocation=allocation,
                                          test_accessed=False, bottleneck_used=False, flow_started=False))
    write_report(run, rows)
    return dict(status='completed', stages=len(rows))


def write_report(run, results):
    lines = ['# Observed-path 2x2 factorial', '',
             'Observed-only rule imitation on 100 train / 20 validation scenes. '
             'No test, simulator truth, prior fitting as a neural target, FactReader, '
             'TemporalReader, Bottleneck or Flow.', '',
             '| Stage | Representation | Selector | Val rule | Moved | ID rename | Ref probe | Event probe |',
             '|---|---|---|---:|---:|---:|---:|---:|']
    for result in results:
        stage = result['stage']
        rep, selector = stage.split('_')[1:]
        val = result['val']
        lines.append(f"| {stage} | {rep} | {selector} | {100 * val['rule_agreement']:.2f}% | "
                     f"{100 * (val['groups'].get('moved') or 0):.2f}% | "
                     f"{100 * result['id_renamed']['rule_agreement']:.2f}% | "
                     f"{100 * result['probes']['val']['location_reference']['after_accuracy']:.2f}% | "
                     f"{100 * result['probes']['val']['event_selection']['accuracy']:.2f}% |")
    lines += ['', 'Deterministic prior regression: 100% by construction; prior-only queries were not used for fitting.',
              'All four stages use hard observed routing and the same pointer/listwise objective.',
              'A low O1/O2 result isolates the corresponding factor; a low O3 after healthy O1/O2 indicates an interface interaction.']
    (Path(run) / 'RESULTS.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('initialize', 'run'))
    parser.add_argument('--run', required=True)
    parser.add_argument('--config', default=str(ROOT / 'configs/observed_factorial.json'))
    parser.add_argument('--dataset', default=str(DATA / 'trajectories/pilot_v1'))
    args = parser.parse_args()
    if args.mode == 'initialize':
        print(initialize(args.run, read_json(args.config), args.dataset))
    else:
        result = run_pipeline(args.run)
        if result['status'] != 'completed':
            raise SystemExit(2)


if __name__ == '__main__':
    main()
