"""SGM graph adapter and metrics for the *official* LG-VAE implementation.

Only topology, relation types and node types are reconstructed in this experiment.
Node names/row correspondence and the magnetic charge q are transmitted metadata.
No graph, adjacency, spectral features or attributes are passed to the decoder.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.utils import to_dense_adj

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / 'vendor/lg_flow'
COMMIT = '89cb0e06eaf23ecede639a4f21bfc1001142ded9'
NODE_TYPES = ('house', 'floor', 'room', 'furniture', 'object')


def _load(name, path, package=False):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, path, submodule_search_locations=[str(path.parent)] if package else None)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def official_modules():
    # Avoid generic 'models'/'datasets' names and optional molecule/Flow imports.
    models = _load('_lgvae_official_models', UPSTREAM / 'models/__init__.py', True)
    transforms = _load('_lgvae_official_transforms', UPSTREAM / 'datasets/utils.py')
    return models, transforms


def graph_data(row, relations, num_vecs=64, spectral=True, *, public_evaluation=False):
    if row.get('test_accessed', True) and not public_evaluation:
        raise ValueError('Missing/invalid no-test provenance')
    graph = row['graph']
    nodes = sorted(graph['nodes'], key=lambda n: n['key'])
    keys = [n['key'] for n in nodes]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError('Empty or duplicate node registry')
    index = {k: i for i, k in enumerate(keys)}
    edges, labels, seen = [], [], set()
    for edge in graph['edges']:
        pair = (index[edge['source']], index[edge['target']])
        if pair[0] == pair[1]:
            raise ValueError('LG-VAE masks self edges; cannot silently discard them')
        if pair in seen:
            raise ValueError('Multiple edges per ordered pair require a multi-label decoder')
        seen.add(pair)
        edges.append(pair)
        labels.append(relations.index(edge['relation']))
    edge_index = torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous()
    edge_labels = torch.tensor(labels, dtype=torch.long)
    data = Data(
        x=torch.tensor([[NODE_TYPES.index(n['type'])] for n in nodes], dtype=torch.long),
        edge_index=edge_index,
        # TPU Tile has one edge type. For SGM, preserve each categorical relation.
        edge_attr=F.one_hot(edge_labels, len(relations)).float(),
        edge_labels=edge_labels, num_nodes=len(nodes))
    if spectral:
        _, transforms = official_modules()
        data = transforms.Transform(True, False, True, num_vecs)(data)
        data = transforms.OrbitTransform()(data)
        transforms.pop_preprocess_times(data)
    return data, keys


def build_model(cfg, relations):
    models, _ = official_modules()
    encoder_cfg = SimpleNamespace(num_vecs=cfg['num_vecs'], pe_dim=cfg['latent_dim'],
                                  modulation=cfg['modulation'], phi_model='mlp', rho_model='gin')
    phi = SimpleNamespace(hidden_dim=cfg['width'], bias=True)
    rho = SimpleNamespace(num_layers=cfg['layers'], embed_dim=cfg['width'], norm='batch_norm')
    encoder = models.EncodermLPE(len(NODE_TYPES), 1, len(relations), encoder_cfg, phi, rho, 0.)
    decoder = models.DecoderDirected(cfg['latent_dim'], 4096, cfg['ds_dim'],
                                     len(NODE_TYPES), len(relations), 0.)
    return models.AutoencoderKL(encoder, decoder, directed=True)


def targets(batch):
    # Matches upstream main_ae: class 0 = absent; relation classes start at 1.
    return to_dense_adj(batch.edge_index, batch.batch, batch.edge_labels + 1).long()


def hard_edge_loss(logits, true, mask, negatives_per_positive=1.):
    """Graph-balanced CE on all true edges and the hardest absent pairs.

    This is a training-only auxiliary loss. Neither edge counts nor labels are
    available to decoding. Padding/self pairs are excluded by the decoder mask.
    Retaining positive-edge CE prevents suppressing false edges by deleting all
    edges. Original all-pair CE remains the primary objective.
    """
    if negatives_per_positive <= 0:
        raise ValueError('negatives_per_positive must be positive')
    losses = []
    for scores, labels, valid in zip(logits, true, mask):
        scores, labels = scores[valid], labels[valid]
        if not labels.numel():
            continue
        ce = F.cross_entropy(scores, labels, reduction='none')
        positive, negative = ce[labels > 0], ce[labels == 0]
        terms = []
        if positive.numel():
            terms.append(positive.mean())
        if negative.numel():
            import math
            k = min(negative.numel(), max(1, math.ceil(positive.numel() * negatives_per_positive)))
            terms.append(negative.topk(k).values.mean())
        losses.append(torch.stack(terms).mean())
    return torch.stack(losses).mean() if losses else logits.sum() * 0.


def loss_fn(model, batch, kl_weight, hard_edge_weight=0., negatives_per_positive=1.):
    if hard_edge_weight < 0:
        raise ValueError('hard_edge_weight must be nonnegative')
    logits, node_logits, edge_mask, _, posterior = model(batch, sample_posterior=True)
    true = targets(batch)
    edge = F.cross_entropy(logits[edge_mask], true[edge_mask])
    node = F.cross_entropy(node_logits, batch.x[:, 0])
    kl = posterior.kl().mean()
    loss = edge + node + kl_weight * kl
    stats = {'edge_ce': float(edge.detach()), 'node_ce': float(node.detach()), 'kl': float(kl.detach())}
    # The default takes exactly the historical loss path (including RNG use).
    if hard_edge_weight:
        hard = hard_edge_loss(logits, true, edge_mask, negatives_per_positive)
        loss = loss + hard_edge_weight * hard
        stats['hard_edge_ce'] = float(hard.detach())
    return loss, {**stats, 'loss': float(loss.detach())}


class GraphMetrics:
    def __init__(self):
        self.counts = {k: [0, 0, 0] for k in ('all', 'dynamic', 'static')}
        self.graphs = self.exact = self.edge_exact = self.node_correct = self.nodes = 0
        self.pair_correct = self.pairs = 0

    def add(self, pred, true, pred_types, true_types):
        n = len(true_types)
        mask = ~torch.eye(n, dtype=torch.bool, device=true.device)
        dynamic = (true_types == NODE_TYPES.index('object'))[None, :].expand(n, n)
        for key, select in (('all', mask), ('dynamic', mask & dynamic), ('static', mask & ~dynamic)):
            # Wrong relation type counts as both a false positive and a false negative.
            tp = ((pred == true) & (true > 0) & select).sum()
            fp = ((pred > 0) & (pred != true) & select).sum()
            fn = ((true > 0) & (pred != true) & select).sum()
            for j, value in enumerate((tp, fp, fn)):
                self.counts[key][j] += int(value)
        edge_ok = bool((pred[mask] == true[mask]).all())
        node_ok = bool((pred_types == true_types).all())
        self.graphs += 1
        self.edge_exact += int(edge_ok)
        self.exact += int(edge_ok and node_ok)
        self.nodes += n
        self.node_correct += int((pred_types == true_types).sum())
        self.pairs += int(mask.sum())
        self.pair_correct += int((pred[mask] == true[mask]).sum())

    def result(self):
        result = {'graphs': self.graphs, 'exact_graphs': self.exact,
                  'whole_graph_accuracy': self.exact / max(1, self.graphs),
                  'whole_edge_graph_accuracy': self.edge_exact / max(1, self.graphs),
                  'node_type_accuracy': self.node_correct / max(1, self.nodes),
                  'all_pair_accuracy': self.pair_correct / max(1, self.pairs)}
        for key, (tp, fp, fn) in self.counts.items():
            result[key] = dict(tp=tp, fp=fp, fn=fn, precision=tp / max(1, tp + fp),
                               recall=tp / max(1, tp + fn), f1=2 * tp / max(1, 2 * tp + fp + fn))
        return result


@torch.no_grad()
def evaluate(model, data_list, device, batch_size=8, seed=1501, intervention=None):
    # Upstream modulation is stochastic even in eval; use explicit reproducible seeds.
    model.eval()
    metrics = GraphMetrics()
    devices = [torch.device(device).index or 0] if str(device).startswith('cuda') else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        for start in range(0, len(data_list), batch_size):
            batch = Batch.from_data_list(data_list[start:start + batch_size]).to(device)
            z = model.encode(batch).mode()
            if intervention == 'zero':
                z = torch.zeros_like(z)
            logits, node_logits, _, _, = model.decode(z, batch.batch, batch.q)
            true = targets(batch)
            for i in range(batch.num_graphs):
                a, b = int(batch.ptr[i]), int(batch.ptr[i + 1])
                n = b - a
                metrics.add(logits[i, :n, :n].argmax(-1), true[i, :n, :n],
                            node_logits[a:b].argmax(-1), batch.x[a:b, 0])
    return metrics.result()
