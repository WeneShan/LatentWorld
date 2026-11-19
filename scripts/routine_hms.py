"""Hierarchical Mechanical Search container classifier for public symbolic rooms and furniture."""
from functools import lru_cache
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from memsearch.dataset import NodeFeaturizer
from latentworld.common import read_json


@lru_cache(maxsize=1)
def text_encoder():
    return NodeFeaturizer(['text_embedding'])


@lru_cache(maxsize=512)
def word(label):
    return torch.as_tensor(text_encoder().get_node_text_embedding(SimpleNamespace(label=label)), dtype=torch.float32)


@lru_cache(maxsize=128)
def layout(prefix):
    public = read_json(prefix.with_suffix('.public.json.gz'))
    graph = public['context']
    nodes = {r['id']: r for r in graph['nodes']}
    rooms = [r['id'] for r in graph['nodes'] if r['type'] == 'room']
    parents = {e['target']: e['source'] for e in graph['edges'] if e['relation'] == 'contains'}
    sites = public['candidates']
    floor, = {parents[r] for r in rooms}
    return (word(nodes[floor]['label']), torch.stack([word(nodes[r]['label']) for r in rooms]),
            torch.stack([word(nodes[s]['label']) for s in sites]),
            torch.tensor([rooms.index(parents[s]) for s in sites]),
            torch.stack([word(o['label']) for o in public['objects']]),
            torch.tensor(public['support']), torch.tensor(public['queries'])[:, :4])


def batch(refs, cfg):
    rows = []
    for f, t in refs:
        floor, rooms, sites, parents, objects, support, queries = layout(f)
        q = queries[t]
        rows.append((floor, rooms, sites, parents, objects[q], support[q]))
    return tuple(torch.stack(column).cuda() for column in zip(*rows))


class StaticHMS(nn.Module):
    def __init__(self, checkout):
        super().__init__()
        spec = importlib.util.spec_from_file_location('upstream_hms', Path(checkout)/'hms/models.py')
        upstream = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(upstream)
        # Use SGM's own frozen 96-dimensional public label features. Volume is
        # unobserved on the symbolic tapes and its coordinate stays zero.
        self.container = upstream.NodeEmbedNet(97, 100, num_layers=2)
        self.edges = upstream.EdgeNet(100, 100, 100, edge_feature_combine_method='concat')
        self.head = upstream.ClassifyNet(100, 100, upstream.NodeEmbedNet(96, 100, 2), num_layers=3)

    def message(self, parent, child):
        # Batched form of the released EdgeNet.forward (which takes a Python
        # list of individual child vectors); it uses the same trainable layers.
        x = torch.cat((parent.expand_as(child), child), dim=-1)
        for layer in self.edges.layers:
            x = F.relu(layer(x))
        return x

    def forward(self, floor, rooms, sites, parents, query, candidates):
        idx = torch.arange(len(floor), device=floor.device)
        floor, rooms, sites = (self.container(F.pad(x, (0, 1))) for x in (floor, rooms, sites))
        rooms = self.message(floor[:, None], rooms)
        sites = self.message(rooms[idx[:, None], parents], sites)
        membership = F.one_hot(parents, num_classes=rooms.shape[1]).to(rooms.dtype).transpose(1, 2)
        neighborhood = membership @ sites / membership.sum(-1, keepdim=True).clamp_min(1)
        rooms = .5 * (rooms + neighborhood)  # HMS CombinedNet's parent update
        selected_parents = parents[idx[:, None, None], candidates]
        room_score = self.head(rooms[idx[:, None, None], selected_parents], query[:, :, None])
        site_score = self.head(sites[idx[:, None, None], candidates], query[:, :, None])
        return (room_score * site_score).squeeze(-1)
