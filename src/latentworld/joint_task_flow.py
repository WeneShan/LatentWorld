"""Shared singleton predictor and conditional joint-location corrections."""
from itertools import combinations

import torch
from torch import nn
from torch.nn import functional as F

from .joint_discrete_flow import LocationModel, loss as flow_loss, sample as flow_sample, public_condition


class MarginalHead(nn.Module):
    def __init__(self, width=128, dim=60):
        super().__init__()
        self.input = nn.Linear(dim, width)
        self.cross = nn.MultiheadAttention(width, 4, batch_first=True)
        self.query = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.key = nn.Linear(width, width)

    def forward(self, memory, objects, candidates, mask):
        nodes = self.input(memory)
        rows = torch.arange(len(nodes), device=nodes.device)[:, None]
        q = nodes[rows, objects]
        read = self.cross(q, nodes, nodes, key_padding_mask=~mask, need_weights=False)[0]
        return self.query(q + read) @ self.key(nodes[rows, candidates]).transpose(1, 2) / q.shape[-1]**.5


class JointCorrection(nn.Module):
    joint = True

    def __init__(self, marginal, width=128, layers=4, heads=4, dim=60, sites=8, budget=4):
        super().__init__()
        self.marginal = marginal.requires_grad_(False)
        self.net = LocationModel(dim=dim, width=width, layers=layers, heads=heads)
        nn.init.zeros_(self.net.read.weight)
        nn.init.zeros_(self.net.read.bias)
        sets = torch.tensor(list(combinations(range(sites), budget)))
        self.register_buffer('subsets', F.one_hot(sets, sites).sum(1).bool(), persistent=False)

    def correct(self, base, condition, x, t):
        # Only other revealed symbols may provide a joint correction to an unknown site.
        has_evidence = (x != base.shape[-1]).any(-1)[:, None, None]
        return base + has_evidence * self.net(**condition, x=x, t=t)

    def forward(self, memory, objects, candidates, mask, x, t):
        condition = dict(memory=memory, objects=objects, candidates=candidates, mask=mask)
        return self.correct(self.marginal(**condition), condition, x, t)


class NativeMarginalHead(MarginalHead):
    """Anchor singleton logits in a causal native mobility filter."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        nn.init.zeros_(self.query[-1].weight)
        nn.init.zeros_(self.query[-1].bias)

    def forward(self, memory, objects, candidates, mask, site_prior):
        residual = super().forward(memory, objects, candidates, mask)
        return site_prior.clamp_min(1e-12).log() + 2 * torch.tanh(residual / 2)


class NativeTransitionFlow(JointCorrection):
    def correct(self, base, condition, x, t):
        features = {k:condition[k] for k in ('memory','objects','candidates','mask')}
        revealed = (x != base.shape[-1]).any(-1)[:,None,None]
        delta = self.net(**features, x=x, t=t)
        return base + revealed * (2 * torch.tanh(delta / 2))

    def forward(self, memory, objects, candidates, mask, x, t, site_prior):
        features = dict(memory=memory, objects=objects, candidates=candidates, mask=mask)
        return self.correct(self.marginal(**features, site_prior=site_prior), features, x, t)


def coverage_loss(logits, truth, hidden, subsets):
    """Binary coverage probability for all B=4 sets containing the three visible sites."""
    rows = torch.arange(len(truth), device=truth.device)
    present = subsets[:, truth].permute(1, 0, 2)
    eligible = (present | F.one_hot(hidden, truth.shape[1]).bool()[:, None]).all(-1)
    mass = logits[rows, hidden].softmax(-1) @ subsets.to(logits).T
    error = F.binary_cross_entropy(mass.clamp(1e-7, 1-1e-7), present.all(-1).float(), reduction='none')
    # If the visible items already occupy more sites than the budget, every
    # search set fails regardless of the remaining prediction.
    return ((error * eligible).sum(-1) / eligible.sum(-1).clamp_min(1)).mean()


def joint_objective(model, batch, method):
    condition = public_condition(batch)
    y = batch['y']
    n, count = y.shape
    rows = torch.arange(n, device=y.device)
    order = torch.rand(n, count, device=y.device).argsort(-1)
    rank = order.argsort(-1)
    k = condition['candidates'].shape[1]
    if method == 'flow':
        objective = flow_loss(model, batch)
    elif method == 'ar':
        prefix = torch.randint(count, (n,), device=y.device)
        partial = torch.where(rank < prefix[:, None], y, k)
        logits = model(**condition, x=partial, t=prefix.float()/count)
        next_obj = order[rows, prefix]
        objective = F.cross_entropy(logits[rows, next_obj], y[rows, next_obj])
    else:
        raise ValueError(method)
    hidden = order[:, -1]
    partial = y.clone()
    partial[rows, hidden] = k
    conditional = model(**condition, x=partial, t=y.new_full((n,), (count-1)/count, dtype=torch.float32))
    return objective + .1 * coverage_loss(conditional, y, hidden, model.subsets)


@torch.no_grad()
def draw(model, condition, method, steps):
    if method == 'legacy':
        return flow_sample(model, condition, steps)
    base = model.marginal(**condition)
    if method == 'flow':
        def posterior(x, t, **public):
            return model.correct(base, public, x, t)
        posterior.joint = True
        return flow_sample(posterior, condition, steps)
    if method != 'ar':
        raise ValueError(method)
    n, count, sites = base.shape
    order = torch.rand(n, count, device=base.device).argsort(-1)
    rows = torch.arange(n, device=base.device)
    x = torch.full_like(condition['objects'], sites)
    for i in range(count):
        logits = base if i == 0 else model.correct(base, condition, x, base.new_full((n,), i/count))
        obj = order[:, i]
        x[rows, obj] = torch.multinomial(logits[rows, obj].softmax(-1), 1).flatten()
    return x
