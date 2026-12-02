"""Conditional discrete flow for whole-quartet placements from learned public memory."""
import torch
from torch import nn
import torch.nn.functional as F
from .routine_data import role_history

MASK_TIME_MAX = 1 - 1e-4


class RoutineForecaster(nn.Module):
    def __init__(self, width, history, node_dim=48):
        super().__init__()
        self.events = nn.Sequential(nn.Linear(4 * history, width), nn.SiLU(), nn.Linear(width, width))
        self.graph = nn.Linear(2 * node_dim, width)
        self.fusion = nn.LayerNorm(width)
        self.unary = nn.Sequential(nn.Linear(width + 1, width), nn.SiLU(), nn.Linear(width, 1))
        self.match = nn.Linear(width, width, bias=False)
        self.strength = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 1), nn.Softplus())

    def encode(self, objects, furniture, history, support):
        """Encode the entire public inventory before choosing any query."""
        batch = torch.arange(len(objects), device=objects.device)[:, None, None]
        locations = furniture[batch, support]
        item = objects.unsqueeze(2).expand_as(locations)
        return self.fusion(self.graph(torch.cat((item, locations), -1)) + self.events(role_history(history)))

    def condition(self, latent, query, reset):
        rows = torch.arange(len(latent), device=latent.device)[:, None]
        h = latent[rows, query]
        flag = reset[:, None, None, None].expand(*h.shape[:3], 1)
        unary = self.unary(torch.cat((h, flag), -1)).squeeze(-1)
        # A common offset in the two alternatives carries no location evidence.
        keys = self.match(h - h.mean(2, keepdim=True))
        return unary, keys, reset

    def forward(self, condition, x, t):
        unary, keys, reset = condition
        n, q, _, d = keys.shape
        row = torch.arange(n, device=x.device)[:, None]
        obj = torch.arange(q, device=x.device)[None, :]
        values = keys[row, obj, x.clamp_max(1)]
        evidence = (x != 2)[:, None, :] & ~torch.eye(q, dtype=torch.bool, device=x.device)[None]
        interactions = torch.einsum('biad,bjd->biaj', keys, values) / d**0.5
        change = (interactions * evidence[:, :, None]).sum(-1) / evidence.sum(-1, keepdim=True).clamp_min(1).sqrt()
        weight = self.strength(torch.stack((t, reset), -1))[:, :, None]
        return unary + weight * change


def add_marginal_loss(joint, unary, y, soft, weight):
    kl = F.kl_div(unary.log_softmax(-1), soft, reduction='none').sum(-1).mean()
    marginal = F.cross_entropy(unary.flatten(0, 1), y.flatten())
    return joint + marginal + weight * kl


def joint_loss(model, condition, y, method, mask):
    n, q = y.shape
    if method == 'flow':
        from flow_matching.path import MixtureDiscreteProbPath
        from flow_matching.path.scheduler import PolynomialConvexScheduler
        from flow_matching.loss import MixturePathGeneralizedKL
        path = MixtureDiscreteProbPath(PolynomialConvexScheduler(n=1.0))
        t = torch.rand(n, device=y.device) * MASK_TIME_MAX
        x = path.sample(torch.full_like(y, mask), y, t).x_t
        logits = F.pad(model(condition, x, t), (0, 1), value=-1e9)
        joint = MixturePathGeneralizedKL(path)(logits, y, x, t)
    elif method == 'ar':
        order = torch.rand(n, q, device=y.device).argsort(-1)
        count = torch.randint(q, (n,), device=y.device)
        x = torch.where(order.argsort(-1) < count[:, None], y, mask)
        logits = model(condition, x, count.float()/q)
        rows = torch.arange(n, device=y.device)
        nxt = order[rows, count]
        joint = F.cross_entropy(logits[rows, nxt], y[rows, nxt])
    else:
        raise ValueError(method)
    return joint


def objective(model, condition, y, soft, method, weight):
    unary = model(condition, torch.full_like(y, 2), torch.zeros(len(y), device=y.device))
    joint = joint_loss(model, condition, y, method, 2)
    return add_marginal_loss(joint, unary, y, soft, weight)


def draw_tokens(model, condition, method, tokens, mask, *, generator=None, return_path=False):
    n = len(condition[0])
    device = condition[0].device
    x = torch.full((n, tokens), mask, device=device, dtype=torch.long)
    rows = torch.arange(n, device=device)
    times, order = torch.rand(x.shape, device=device, generator=generator).sort(-1)
    for i in range(tokens):
        t = times[:, i] if method == 'flow' else times.new_full((n,), i/tokens)
        j = order[:, i]
        p = model(condition, x, t)[rows, j].softmax(-1)
        x[rows, j] = torch.multinomial(p, 1, generator=generator)[:, 0]
    return (x, order, times) if return_path else x


@torch.no_grad()
def sample(model, condition, samples, method):
    # Linear MASK-source path: survival 1-s, hence each coordinate has one
    # independent Uniform(0,1) jump time. A revealed symbol is absorbing.
    n, q = condition[0].shape[:2]
    samples_by_chunk = []
    for start in range(0, samples, 128):
        size = min(128, samples-start)
        cond = tuple(v.repeat_interleave(size, dim=0) for v in condition)
        x = draw_tokens(model, cond, method, q, 2)
        samples_by_chunk.append(x.reshape(n, size, q).cpu())
    return torch.cat(samples_by_chunk, dim=1).numpy()
