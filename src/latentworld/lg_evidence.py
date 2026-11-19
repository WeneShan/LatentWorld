"""LG-VAE node evidence extension and a conditional, variable-node Flow.

The frozen 24-d topology code/decoder is preserved. A second LG-VAE encoder
learns a 24-d evidence code per node. This is N x 48, not fixed-capacity memory.
Neither decoder nor online Flow is given the evidence table or target edges.
"""
from __future__ import annotations

import copy
import hashlib
import math

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.data import Batch

from .lg_vae_sgm import build_model, graph_data, NODE_TYPES, targets
from .relation_evidence import update_registry


def tensorize(row, relations, cfg, cache, *, public_evaluation=False):
    data, keys = graph_data(row, relations, spectral=False, public_evaluation=public_evaluation)
    digest = hashlib.sha256()
    for tensor in (data.x, data.edge_index, data.edge_labels):
        digest.update(str((tuple(tensor.shape), str(tensor.dtype))).encode())
        digest.update(tensor.numpy().tobytes())
    key = digest.hexdigest()
    if key not in cache:
        cache[key], _ = graph_data(row, relations, num_vecs=cfg['num_vecs'], public_evaluation=public_evaluation)
    data = cache[key].clone()
    evidence = row['evidence']
    feature = torch.tensor([evidence['node_features'][k] for k in keys], dtype=torch.float32)
    data.x = torch.cat([data.x.float(), feature], -1)
    history, valid = [], []
    for source, target, rel in zip(*data.edge_index.tolist(), data.edge_labels.tolist()):
        values = evidence['edges'].get((keys[source], keys[target], relations[rel]))
        valid.append(values is not None)
        values = values or [0., 0., 0., 0.]
        history.append([math.log1p(v) for v in values[:3]] + [values[3]])
    data.history = torch.tensor(history, dtype=torch.float32).reshape(-1, 4)
    data.history_valid = torch.tensor(valid, dtype=torch.bool)
    data.edge_attr = torch.cat([data.edge_attr, data.history, data.history_valid.float()[:, None]], -1)
    return {'data': data, 'keys': keys, 'scene': row['scene'], 'step': row['step'],
            'time': row['evidence']['time'], 'observation': row['observation']}


class EvidenceCodec(nn.Module):
    def __init__(self, cfg, relations, base_state=None):
        super().__init__()
        self.relations = list(relations)
        self.struct_dim = cfg['latent_dim']
        self.latent_dim = 2 * self.struct_dim
        self.base = build_model(cfg, relations)
        if base_state is not None:
            self.base.load_state_dict(base_state)
        self.base.requires_grad_(False)
        # Deterministic target policy is explicit, not an eval()-only assumption.
        self.base.encoder.modulation = 0.
        self.evidence_encoder = copy.deepcopy(self.base.encoder)
        old = self.evidence_encoder.node_features_embed
        feature = type(old)(len(NODE_TYPES), 4, cfg['width'])
        with torch.no_grad():
            feature.type_embed.weight.copy_(old.embed.weight)
            feature.feat_proj.weight.zero_()
            feature.feat_proj.bias.zero_()
        self.evidence_encoder.node_features_embed = feature
        old = self.evidence_encoder.edge_features_embed
        feature = nn.Linear(len(relations) + 5, cfg['width'])
        with torch.no_grad():
            feature.weight.zero_()
            feature.weight[:, :len(relations)].copy_(old.weight)
            feature.bias.copy_(old.bias)
        self.evidence_encoder.edge_features_embed = feature
        self.relation_embed = nn.Embedding(len(relations), 16)
        self.attribute_head = nn.Sequential(nn.Linear(4 * self.latent_dim + 16, 128), nn.SiLU(),
                                           nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 4))
        self.base.eval()

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    @torch.no_grad()
    def topology_code(self, data):
        topology = data.clone()
        topology.x = data.x[:, :1].long()
        topology.edge_attr = data.edge_attr[:, :len(self.relations)]
        return self.base.encode(topology).mode()

    def encode(self, data):
        topology = data.base_z if hasattr(data, 'base_z') else self.topology_code(data)
        parameters = self.evidence_encoder(data)
        mean, logvar = parameters.chunk(2, dim=-1)
        return torch.cat([topology, mean], -1), logvar.clamp(-30, 20)

    def decode(self, z, batch, q):
        return self.base.decode(z[:, :self.struct_dim], batch, q)

    def attributes(self, z, batch, source, target, relation):
        # Only latent/query indices enter here; no graph/evidence feature bypass.
        count = int(batch.max()) + 1
        pool = z.new_zeros(count, z.shape[-1]).index_add(0, batch, z)
        sizes = torch.bincount(batch, minlength=count).to(z.dtype).clamp_min(1)
        pool = pool / sizes[:, None]
        inputs = torch.cat([z[source], z[target], z[source] * z[target],
                            pool[batch[source]], self.relation_embed(relation)], -1)
        raw = self.attribute_head(inputs)
        return torch.cat([F.softplus(raw[:, :3]), raw[:, 3:]], -1)

    def attribute_loss(self, z, data):
        keep = data.history_valid
        if not keep.any():
            return z.sum() * 0
        source, target = data.edge_index[:, keep]
        prediction = self.attributes(z, data.batch, source, target, data.edge_labels[keep])
        truth = data.history[keep]
        # Prevent rare negative evidence from disappearing into a mostly-positive mean.
        regression = F.smooth_l1_loss(prediction[:, :3], truth[:, :3], reduction='none').mean(-1)
        classification = F.binary_cross_entropy_with_logits(prediction[:, 3], truth[:, 3], reduction='none')
        per_record = regression + .25 * classification
        groups = [per_record[truth[:, 3] == value].mean() for value in (0., 1.) if (truth[:, 3] == value).any()]
        return torch.stack(groups).mean()

    def loss(self, data):
        z, logvar = self.encode(data)
        attribute = self.attribute_loss(z, data)
        mean = z[:, self.struct_dim:]
        kl = .5 * (mean.square() + logvar.exp() - logvar - 1).mean()
        return attribute + 1e-6 * kl, {'attribute': float(attribute.detach()), 'kl': float(kl.detach())}


class StateNormalizer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer('mean', torch.zeros(dim))
        self.register_buffer('std', torch.ones(dim))
        self.register_buffer('q_mean', torch.tensor(0.))
        self.register_buffer('q_std', torch.tensor(1.))

    @torch.no_grad()
    def fit(self, states):
        z = torch.cat([v['z'] for v in states])
        q = torch.stack([v['q'].reshape(()) for v in states]).log()
        self.mean.copy_(z.mean(0))
        self.std.copy_(z.std(0, unbiased=False).clamp_min(.05))
        self.q_mean.copy_(q.mean())
        self.q_std.copy_(q.std(unbiased=False).clamp_min(.1))

    def pack(self, z, q):
        header = z.new_zeros(1, z.shape[-1])
        header[0, 0] = (q.reshape(()).log() - self.q_mean) / self.q_std
        return torch.cat([header, (z - self.mean) / self.std], 0)

    def unpack(self, state):
        z = state[1:] * self.std + self.mean
        # Numerical guard; does not use target graph edge count or true q.
        logq = (state[0, 0] * self.q_std + self.q_mean).clamp(-14., math.log(.25))
        return z, logq.exp().reshape(1)


def identity_code(key, dimension=16):
    values = hashlib.shake_256(key.encode()).digest(dimension)
    return torch.tensor([(v / 127.5 - 1) for v in values], dtype=torch.float32)


def transition_inputs(previous_keys, event, old_state, delta_time, relations):
    """Pure online boundary. Target graph, counters, and future nodes are absent."""
    keys = update_registry(previous_keys, event)
    old_index = {k: i + 1 for i, k in enumerate(previous_keys)}
    old = old_state.new_zeros(len(keys) + 1, old_state.shape[-1])
    old[0] = old_state[0]
    identity = old_state.new_zeros(len(keys) + 1, 18)
    identity[0, -1] = 1
    for i, key in enumerate(keys, 1):
        identity[i, :16] = identity_code(key).to(old.device)
        identity[i, 16] = float(key not in old_index)
        if key in old_index:
            old[i] = old_state[old_index[key]]
    by_description = {k.split('::', 2)[2]: k for k in keys if k.startswith('object::')}
    obs = []
    common = [math.log1p(delta_time), float(event.get('exhaustive', False)),
              float(event.get('detection_probability', 0.))]
    location = identity_code(event['location'])
    obs.append(torch.cat([location, torch.zeros(16 + len(relations)), torch.tensor(common + [1.])]))
    seen = set()
    for record in event.get('records', []):
        key = by_description[record['description']]
        pair = (key, record['relation'])
        if pair in seen:
            continue
        seen.add(pair)
        relation = torch.zeros(len(relations))
        relation[relations.index(record['relation'])] = 1
        obs.append(torch.cat([location, identity_code(key), relation, torch.tensor(common + [0.])]))
    return keys, old, identity, torch.stack(obs).to(old.device)


def reorder_state(state, source_keys, target_keys):
    if set(source_keys) != set(target_keys) or len(source_keys) != len(target_keys):
        raise ValueError('Birth/identity mismatch; target graph cannot supply missing nodes')
    index = {k: i + 1 for i, k in enumerate(source_keys)}
    return state[[0] + [index[k] for k in target_keys]]


class NodeEvidenceFlow(nn.Module):
    def __init__(self, dim, relation_count, width=128, depth=3, heads=4):
        super().__init__()
        self.input = nn.Linear(dim, width)
        self.identity = nn.Linear(18, width)
        self.observation = nn.Linear(36 + relation_count, width)
        self.role = nn.Embedding(3, width)
        self.time = nn.Sequential(nn.Linear(4, width), nn.SiLU(), nn.Linear(width, width))
        layer = nn.TransformerEncoderLayer(width, heads, width * 4, dropout=0.,
                                            activation='gelu', batch_first=True, norm_first=True)
        self.network = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim))

    def velocity(self, noisy, tau, old, identity, obs):
        t = torch.stack([tau, tau.square(), torch.sin(math.pi*tau), torch.cos(math.pi*tau)])
        noise_tokens = self.input(noisy) + self.identity(identity) + self.role.weight[0]
        old_tokens = self.input(old) + self.identity(identity) + self.role.weight[1]
        obs_tokens = self.observation(obs) + self.role.weight[2]
        tokens = torch.cat([noise_tokens, old_tokens, obs_tokens], 0) + self.time(t)
        result = self.output(self.network(tokens[None])[0, :len(noisy)])
        mask = torch.ones_like(result)
        mask[0, 1:] = 0
        return result * mask

    def loss(self, target, old, identity, obs, tau=None, noise=None):
        tau = torch.rand((), device=target.device) if tau is None else tau
        noise = torch.randn_like(target) if noise is None else noise.clone()
        noise[0, 1:] = 0
        noisy = (1-tau)*noise + tau*target
        velocity = self.velocity(noisy, tau, old, identity, obs)
        error = (velocity - (target-noise)).square()
        loss = error[1:].mean() + error[0, 0]
        return loss, noisy + (1-tau)*velocity

    @torch.no_grad()
    def sample(self, old, identity, obs, steps=16, noise=None):
        if steps < 1:
            raise ValueError('Flow steps must be positive')
        state = torch.randn_like(old) if noise is None else noise.clone()
        state[0, 1:] = 0
        for index in range(steps):
            tau = state.new_tensor(index / steps)
            state = state + self.velocity(state, tau, old, identity, obs) / steps
        return state
