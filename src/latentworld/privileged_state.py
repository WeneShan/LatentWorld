"""Query-independent privileged encoder and a latent-only structured decoder."""
import hashlib

import torch
from torch import nn
from torch.nn import functional as F

from .belief_data import sanitize_world
from .data import locations
from .flow_data import Query, current_query, layout_records, validate_observation
from .flow_model import LatentBottleneck, location_reference_code

READER_CONTRACT = 'neural_bound_records_v1'


def _record(text, reference=None, *, kind='layout', time=0, exhaustive=0., reliability=1., present=0., dt=0.,
            subject=None, label=None, category=None, relation=None):
    return dict(text=text, reference=reference, record_kind=kind,
                features=[time / 100., float(exhaustive), reliability, present, dt,
                          float(kind == 'world'), float(kind == 'observation'), float(kind == 'query')],
                subject=subject, label=label, category=category, relation=relation)


def subject_reference_code(text, dimension):
    """Stable shared code for an observed object description.

    This is an identity coordinate for the *input evidence*, analogous to the
    location reference code.  It does not assign a persistent latent slot or
    reveal simulator ``object_id``; the same public description simply has to
    be comparable when it occurs in a world record and in a query.
    """
    if not text:
        return torch.zeros(dimension)
    raw = hashlib.shake_256(('subject:' + str(text)).encode()).digest(dimension)
    return torch.tensor([2. * (byte & 1) - 1 for byte in raw])


def _public_layout_records(context):
    layout_records(context)  # Validate the public whitelist before tensorization.
    result = []
    for node in context['nodes']:
        result.append(_record('%s; %s; %s; %s' % (node['type'], node['description'], node['label'], node['category']),
                              node['id'] if node['type'] == 'furniture' else None))
    # Both endpoints remain bound in one record; identity never comes from list position.
    for edge in context['edges']:
        refs = ' '.join(k for k in (edge['source'], edge['target']) if k.startswith('location '))
        result.append(_record('public relation ' + edge['relation'], refs or None))
    return result


def privileged_state_records(context, world, time, *, include_layout=True):
    world = sanitize_world(world)
    if set(world) != set(locations(context)):
        raise ValueError('Full state must cover all public candidate locations')
    records = _public_layout_records(context) if include_layout else []
    for location in sorted(world):
        for obj in sorted(world[location], key=lambda o: tuple(o[k] for k in sorted(o))):
            # T5 describes semantics; exact location identity is a separate shared channel.
            text = '%s; class %s; category %s; relation %s' % (
                obj['description'], obj['label'], obj['category'], obj['relation'])
            records.append(_record(text, location, kind='world', time=time, present=1.,
                                  subject=obj['description'], label=obj['label'],
                                  category=obj['category'], relation=obj['relation']))
    return records or [_record('empty state', kind='empty', time=time)]


def public_evidence_records(context, observation=None, *, time=1, dt=0):
    records = _public_layout_records(context)
    records.append(_record('world transition', kind='control', time=time, dt=dt))
    if observation is not None:
        validate_observation(observation)
        if observation['time'] != time or observation['location'] not in locations(context):
            raise ValueError('Observation time/location does not match current prior')
        args = dict(kind='observation', time=time, exhaustive=observation['exhaustive'],
                    reliability=observation['detection_probability'])
        records.append(_record('inspected area', observation['location'], **args))
        for obj in observation['records']:
            text = '%s; class %s; category %s; relation %s' % (
                obj['description'], obj['label'], obj['category'], obj['relation'])
            records.append(_record(text, observation['location'], subject=obj['description'],
                                  label=obj['label'], category=obj['category'],
                                  relation=obj['relation'], present=1., **args))
    return records


class LocationEncoder(nn.Module):
    """The EXACT same learned reference projection for evidence and candidates."""
    def __init__(self, cfg, width):
        super().__init__()
        self.references = cfg.get('reference_dimension', 64)
        self.projection = nn.Sequential(nn.Linear(self.references, width, bias=False),
                                        nn.LayerNorm(width, elementwise_affine=False))

    def forward(self, candidates):
        device = next(self.parameters()).device
        codes = torch.stack([location_reference_code(c or '', self.references) for c in candidates]).to(device)
        return F.normalize(self.projection(codes.float()), dim=-1)


class SubjectEncoder(nn.Module):
    """Shared query/fact key encoder for the structured pointer path."""
    def __init__(self, cfg, encoder, width):
        super().__init__()
        self.encoder = encoder
        self.references = cfg.get('reference_dimension', 64)
        self.projection = nn.Sequential(nn.Linear(encoder.dimension, width, bias=False),
                                        nn.LayerNorm(width, elementwise_affine=False))
        self.identity = nn.Linear(self.references, width, bias=False)

    def forward(self, subjects):
        device = next(self.parameters()).device
        values = self.encoder.pool([str(subject) for subject in subjects]).to(device).float()
        codes = torch.stack([subject_reference_code(s, self.references) for s in subjects]).to(device)
        mask = values.new_tensor([bool(s) for s in subjects]).unsqueeze(-1)
        return F.normalize(self.projection(values) + self.identity(codes), dim=-1) * mask


class StructuredRecordAdapter(nn.Module):
    def __init__(self, cfg, encoder):
        super().__init__()
        self.encoder, self.dimension = encoder, cfg['dimension']
        width = cfg.get('decoder_width', cfg['dimension'] // 2)
        self.locations = LocationEncoder(cfg, width)
        # Subject identity is part of the evidence contract.  Previously the
        # full-state diagnostic selected a matching subject with Python
        # equality, while the latent path only received a pooled text token.
        # Keep a shared, trainable subject channel in both record and query
        # embeddings so the bottleneck has to preserve object--location
        # binding instead of relying on that oracle shortcut.
        if self.dimension != 2 * width:
            raise ValueError('Bound records require dimension = 2 * decoder_width')
        self.subject = SubjectEncoder(cfg, encoder, width)
        self.semantic = nn.Sequential(nn.Linear(encoder.dimension + 8, width), nn.GELU(), nn.LayerNorm(width))
        self.output = nn.Sequential(nn.Linear(2 * width, self.dimension), nn.GELU(), nn.LayerNorm(self.dimension))
        # Keep a stable shared identity coordinate in the record embedding.  A
        # completely free mixing layer made P1 spend most of its budget
        # rediscovering that a world record's location must be comparable with
        # the candidate location code.  This residual is still trainable, but
        # starts as an explicit identity-preserving bridge.
        self.identity_residual = nn.Linear(width, self.dimension, bias=False)
        with torch.no_grad():
            self.identity_residual.weight.zero_()
            self.identity_residual.weight[:width, :width].copy_(torch.eye(width))
        self.subject_residual = nn.Linear(width, self.dimension, bias=False)
        with torch.no_grad():
            self.subject_residual.weight.zero_()
            self.subject_residual.weight[:width, :width].copy_(torch.eye(width))
        # Separate coordinates in input facts, not entity-assigned latent slots.
        with torch.no_grad():
            self.subject_residual.weight.zero_()
            self.subject_residual.weight[width:, :width].copy_(torch.eye(width))
        self.semantic_scale = nn.Parameter(torch.tensor(.01))
        self.kind = nn.Embedding(6, self.dimension)
        nn.init.normal_(self.kind.weight, std=.01)

    def forward(self, records):
        if not records:
            raise ValueError('Empty evidence needs an explicit empty/control record')
        device = next(self.parameters()).device
        text = self.encoder.pool([r['text'] for r in records]).to(device).float()
        kinds = {'layout': 0, 'world': 1, 'observation': 2, 'empty': 3, 'query': 4, 'control': 5}
        with torch.autocast(device.type, enabled=False):
            numeric = torch.tensor([r['features'] for r in records], device=device, dtype=torch.float32)
            identity = self.locations([r.get('reference') for r in records])
            semantic = self.semantic(torch.cat([text, numeric], -1))
            subject_text = [str(r.get('subject') or '') for r in records]
            subject = self.subject(subject_text)
            value = (self.semantic_scale * self.output(torch.cat([semantic, identity], -1))
                     + self.identity_residual(identity)
                     + self.subject_residual(subject))
            value = value + self.kind(torch.tensor([kinds[r['record_kind']] for r in records], device=device))
        return value.unsqueeze(0)


class WorldStateDecoder(nn.Module):
    """Queries control attention; all scored values must pass through Z."""
    def __init__(self, cfg, encoder, adapter=None):
        super().__init__()
        self.cfg, self.width = cfg, cfg.get('decoder_width', cfg['dimension'] // 2)
        self.adapter = adapter if adapter is not None else StructuredRecordAdapter(cfg, encoder)
        self.memory = nn.Linear(cfg['dimension'], self.width, bias=False)
        self.keys = nn.Linear(cfg['dimension'], self.width, bias=False)
        with torch.no_grad():
            self.memory.weight.zero_()
            self.memory.weight[:, :self.width].copy_(torch.eye(self.width))
            self.keys.weight.zero_()
            self.keys.weight[:, self.width:].copy_(torch.eye(self.width))
        self.query = nn.Linear(self.width, self.width, bias=False)
        self.attention = nn.MultiheadAttention(self.width, cfg.get('decoder_heads', 4), dropout=0.,
                                               bias=False, batch_first=True)
        with torch.no_grad():
            self.query.weight.copy_(torch.eye(self.width))
            self.attention.in_proj_weight.copy_(torch.eye(self.width).repeat(3, 1))
            self.attention.out_proj.weight.copy_(torch.eye(self.width))
        self.log_attention_scale = nn.Parameter(torch.tensor(2.))
        self.read = nn.Sequential(nn.LayerNorm(self.width, elementwise_affine=False),
                                  nn.Linear(self.width, self.width, bias=False))
        self.offset = nn.Linear(self.width, 1, bias=False)  # Common probability bias ALSO comes from memory.
        self.rank_weight = cfg.get('rank_weight', .1)
        self.binding_weight = cfg.get('binding_weight', .1)
        self.attribute_encoder = SubjectEncoder(cfg, encoder, self.width)
        self.category_head = nn.Linear(self.width, self.width, bias=False)
        self.relation_head = nn.Linear(self.width, self.width, bias=False)
        self.presence_head = nn.Linear(self.width, 1, bias=False)

    @property
    def locations(self):
        return self.adapter.locations

    @property
    def subject(self):
        return self.adapter.subject

    @staticmethod
    def _validate_queries(queries):
        if not queries or any(not isinstance(q, Query) or q.kind != 'current_location' for q in queries):
            raise TypeError('v4 only accepts typed current_location queries')
        if any(q.candidates != queries[0].candidates for q in queries):
            raise ValueError('A query batch must have a shared candidate list')

    def _read_memory(self, memory, queries):
        """Decode a tensor memory after the input path has been validated.

        P1's direct decoder and P2's latent decoder deliberately call this same
        method.  Keeping the query/candidate scoring code in one place makes the
        bottleneck comparison causal rather than an accidental decoder rewrite.
        """
        if memory.ndim != 3 or memory.shape[-1] != self.cfg['dimension']:
            raise ValueError('Expected memory [batch, slots, dimension]')
        self._validate_queries(queries)
        # FP32 keeps permutation checks stable and avoids near-tie BF16 rankings.
        with torch.autocast(memory.device.type, enabled=False):
            q = self.subject([q.subject for q in queries]).unsqueeze(0).expand(memory.shape[0], -1, -1)
            values = self.memory(memory.float())
            keys = F.normalize(self.keys(memory.float()), dim=-1)
            scale = self.log_attention_scale.clamp(-2., 5.).exp() * (self.width * self.attention.num_heads) ** .5
            read, _ = self.attention(self.query(q) * scale, keys, values, need_weights=False)
            return read

    def _decode_memory(self, memory, queries):
        return self._score_location(self._read_memory(memory, queries), queries[0].candidates)

    def reconstruct(self, memory, queries, categories, relations):
        """Training-only set probes. Targets never enter this method."""
        read = self._read_memory(memory, queries)
        return dict(location=self._score_location(read, queries[0].candidates),
                    category=self.category_head(read) @ self.attribute_encoder(categories).T,
                    relation=self.relation_head(read) @ self.attribute_encoder(relations).T,
                    presence=self.presence_head(read).squeeze(-1))

    def _score_location(self, location, candidates):
        read = self.read(location)
        candidate_values = self.locations(candidates)
        return read @ candidate_values.T + self.offset(read)

    def forward_many(self, memory, queries):
        return self._decode_memory(memory, queries)

    def forward(self, memory, query):
        return self.forward_many(memory, [query])[:, 0]

    def probabilities(self, memory_bank, query):
        if memory_bank.ndim == 3:
            memory_bank = memory_bank.unsqueeze(0)
        b, p, k, d = memory_bank.shape
        logits = self(memory_bank.reshape(b * p, k, d), query).reshape(b, p, -1)
        return logits.sigmoid(), logits


class DirectFullStateDecoder(WorldStateDecoder):
    """P1 decoder that reads full privileged records without a latent bottleneck.

    The module names and scoring path intentionally match :class:`WorldStateDecoder`.
    A P1 checkpoint can therefore initialize P2's decoder exactly.  This direct
    reader is deliberately neural: it cross-attends the query subject to full
    world records and never uses Python subject equality or an oracle record
    index.  P1 therefore tests the same subject/location contract that P2 must
    preserve through the latent bottleneck.
    """

    def forward_many(self, records, queries):
        if not isinstance(records, list) or not records:
            raise TypeError('Direct full-state decoding expects a non-empty record list')
        if len(records) > self.cfg.get('set_max_length', 512):
            raise ValueError('Full state exceeds set_max_length; truncation is forbidden')
        self._validate_queries(queries)
        world = [record for record in records if record.get('record_kind') == 'world']
        if not world:
            raise ValueError('Direct full-state decoding needs world fact records')
        return self._decode_memory(self.adapter(world), queries)


def target_labels(query, positives, device):
    if not set(positives).issubset(query.candidates):
        raise ValueError('Supervision contains a non-candidate answer')
    return torch.tensor([[float(c in positives) for c in query.candidates]], device=device)


def many_state_loss(decoder, memory, examples):
    logits = decoder.forward_many(memory, [q for q, _ in examples])[0]
    if isinstance(memory, (list, tuple)):
        device = next(decoder.parameters()).device
    else:
        device = memory.device
    targets = torch.cat([target_labels(q, p, device) for q, p in examples])
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    pairs = []
    for scores, y in zip(logits, targets):
        pos, neg = scores[y.bool()], scores[~y.bool()]
        pairs.append(F.softplus(neg[:, None] - pos[None, :]).mean() if pos.numel() and neg.numel() else scores.sum() * 0)
    rank = torch.stack(pairs).mean()
    return bce + decoder.rank_weight * rank, {'bce': float(bce.detach()), 'rank': float(rank.detach()),
                                            'logits': logits.detach(), 'target': targets.detach()}


def listwise_state_loss(decoder, memory, examples):
    """Candidate-ranking loss used by the P1 pointer diagnostic.

    A full SGM scene has many negative candidate locations.  Independent BCE
    can reduce its loss by making every candidate small, so P1 uses a
    multi-positive cross entropy plus pairwise ranking. Unlike log-sum-exp
    over positives, this supervises EVERY positive, including duplicate
    descriptions at multiple locations.
    """
    logits = decoder.forward_many(memory, [q for q, _ in examples])[0]
    device = next(decoder.parameters()).device if isinstance(memory, (list, tuple)) else memory.device
    targets = torch.cat([target_labels(q, p, device) for q, p in examples])
    values = []
    binding_values = []
    for scores, target in zip(logits, targets):
        positive = scores[target.bool()]
        if not positive.numel():
            raise ValueError('Listwise state loss received a query without a positive candidate')
        values.append(torch.logsumexp(scores, 0) - positive.mean())
        negative = scores[~target.bool()]
        if negative.numel():
            binding_values.append(F.softplus(negative[:, None] - positive[None, :]).mean())
    listwise = torch.stack(values).mean()
    binding = (torch.stack(binding_values).mean() if binding_values else listwise * 0.)
    loss = listwise + getattr(decoder, 'binding_weight', 0.) * binding
    return loss, {'listwise': float(listwise.detach()), 'binding': float(binding.detach()),
                  'logits': logits.detach(), 'target': targets.detach()}


def state_loss(decoder, memory, query, positives):
    return many_state_loss(decoder, memory, [(query, positives)])


class PrivilegedStateTeacher(nn.Module):
    def __init__(self, cfg, encoder, pretrained=False):
        super().__init__()
        self.cfg, self.encoder = cfg, encoder
        self.adapter = StructuredRecordAdapter(cfg, encoder)
        # P2 adds only compression to P1's exact record representation. ELF is
        # reserved for the Flow transition, not an extra P2-only input change.
        self.bottleneck = LatentBottleneck(cfg, cfg['dimension'])
        self.decoder = WorldStateDecoder(cfg, encoder, adapter=self.adapter)
        if pretrained:
            raise ValueError('Stage A uses the shared record encoder; ELF pretraining belongs to Flow')

    def encode_full(self, context, world, time, *, include_layout=None):
        if include_layout is None:
            include_layout = not self.cfg.get('ladder_world_only', True)
        records = privileged_state_records(context, world, time, include_layout=include_layout)
        if len(records) > self.cfg.get('set_max_length', 512):
            raise ValueError('Full state exceeds set_max_length; truncation is forbidden')
        values = self.adapter(records)
        with torch.autocast(values.device.type, enabled=False):
            return self.bottleneck(values.float())

    forward = encode_full

    def freeze_target(self):
        self.eval()
        self.requires_grad_(False)
        return self


def full_state_query(public, labels, index):
    q = current_query(public, index)
    if labels['steps'][index]['time'] != q.time:
        raise ValueError('State/observation timestamp mismatch')
    return q, labels['steps'][index]['positive_locations'], q.time
