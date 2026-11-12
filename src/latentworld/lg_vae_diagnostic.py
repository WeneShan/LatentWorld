"""Readout probes for cached LG-VAE latents. No graph is a decoder input."""
from __future__ import annotations
import math
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.data import Batch
from torch_geometric.utils import to_dense_batch
from latentworld.lg_vae_sgm import targets, GraphMetrics


class PairMLPDecoder(nn.Module):
    """Ordered pair + latent-only graph context, with the same q side information."""
    def __init__(self, dim, node_types, relations, width=128):
        super().__init__()
        self.dim = dim
        self.pair = nn.Sequential(nn.Linear(5 * dim + 1, width), nn.GELU(),
                                  nn.Linear(width, width), nn.GELU(),
                                  nn.Linear(width, relations + 1))
        self.node_out_proj = nn.Linear(dim, node_types)

    def forward(self, z, batch, q):
        dense, valid = to_dense_batch(z, batch)
        b, n, d = dense.shape
        source = dense[:, :, None, :].expand(b, n, n, d)
        target = dense[:, None, :, :].expand(b, n, n, d)
        context = (dense * valid.unsqueeze(-1)).sum(1) / valid.sum(1).clamp_min(1).unsqueeze(-1)
        context = context[:, None, None, :].expand(b, n, n, d)
        charge = torch.log(q.clamp_min(1e-8)).reshape(b, 1, 1, 1).expand(b, n, n, 1)
        features = torch.cat((source, target, source * target, source - target, context, charge), -1)
        logits = self.pair(features)
        mask = valid[:, :, None] & valid[:, None, :]
        mask = mask & ~torch.eye(n, device=z.device, dtype=torch.bool).unsqueeze(0)
        return logits, self.node_out_proj(z), mask, valid


def pack(items, labels, indices, device):
    # x and adjacency are supervision only: never passed to the decoder call.
    batch = Batch.from_data_list([labels[i] for i in indices]).to(device)
    z = torch.cat([items[i]['z'].detach() for i in indices]).to(device)
    q = torch.stack([items[i]['q'].reshape(()) for i in indices]).to(device)
    if len(z) != batch.num_nodes:
        raise ValueError('Latent/target node count mismatch')
    return z, q, batch


def reconstruction_loss(decoder, z, q, batch):
    edge, node, mask, _ = decoder(z, batch.batch, q)
    edge_ce = F.cross_entropy(edge[mask], targets(batch)[mask])
    node_ce = F.cross_entropy(node, batch.x[:, 0])
    return edge_ce + node_ce, {'edge_ce': float(edge_ce.detach()), 'node_ce': float(node_ce.detach())}


def optimizer(decoder, cfg, device):
    groups = [{'params': [p for p in decoder.parameters() if p.requires_grad and p.dim() >= 2],
               'weight_decay': cfg['weight_decay']},
              {'params': [p for p in decoder.parameters() if p.requires_grad and p.dim() < 2],
               'weight_decay': 0.}]
    return torch.optim.AdamW(groups, lr=cfg['lr'], betas=(.9, .95), fused=str(device).startswith('cuda'))


def lr_at(cfg, update):
    if update < cfg['warmup']:
        return cfg['lr'] * update / cfg['warmup']
    t = min(1., (update - cfg['warmup']) / max(1, cfg['updates'] - cfg['warmup']))
    return cfg['min_lr'] + .5 * (1 + math.cos(math.pi * t)) * (cfg['lr'] - cfg['min_lr'])


def oracle_indices(items, times):
    """Pre-specified times in every validation scene, independent of errors."""
    return [i for i, item in enumerate(items) if item['step'] in set(times)]


@torch.no_grad()
def evaluate_decoder(decoder, items, labels, indices, device, batch_size=8,
                     zero=False, detailed=False):
    decoder.eval()
    overall = GraphMetrics()
    groups = {k: GraphMetrics() for k in ('nodes_lt100', 'nodes_100_149', 'nodes_150_179',
                                         'nodes_ge180', 'steps_1_25', 'steps_26_50',
                                         'steps_51_75', 'steps_76_100')}
    rows = []
    for start in range(0, len(indices), batch_size):
        chosen = indices[start:start + batch_size]
        z, q, batch = pack(items, labels, chosen, device)
        if zero:
            z = torch.zeros_like(z)
        edge, node, mask, _ = decoder(z, batch.batch, q)
        predicted = edge.argmax(-1).cpu()
        node_predicted = node.argmax(-1).cpu()
        true = targets(batch).cpu()
        true_types = batch.x[:, 0].cpu()
        for j, index in enumerate(chosen):
            a, b = int(batch.ptr[j]), int(batch.ptr[j+1])
            n = b - a
            values = (predicted[j, :n, :n], true[j, :n, :n], node_predicted[a:b], true_types[a:b])
            overall.add(*values)
            size_key = 'nodes_lt100' if n < 100 else ('nodes_100_149' if n < 150 else
                       ('nodes_150_179' if n < 180 else 'nodes_ge180'))
            t = items[index]['step']
            time_key = ('steps_1_25', 'steps_26_50', 'steps_51_75', 'steps_76_100')[min(3, (t-1)//25)]
            groups[size_key].add(*values)
            groups[time_key].add(*values)
            if detailed:
                pred, target, npred, ntrue = values
                valid = ~torch.eye(n, dtype=torch.bool)
                rows.append({'index': index, 'scene': items[index]['scene'], 'step': t, 'nodes': n,
                             'extra': int(((pred > 0) & (target == 0) & valid).sum()),
                             'missing': int(((pred == 0) & (target > 0) & valid).sum()),
                             'wrong_relation': int(((pred > 0) & (target > 0) & (pred != target) & valid).sum()),
                             'wrong_node_types': int((npred != ntrue).sum())})
    result = {'overall': overall.result(), 'groups': {k: v.result() for k, v in groups.items()}}
    if detailed:
        result['per_graph'] = rows
    return result
