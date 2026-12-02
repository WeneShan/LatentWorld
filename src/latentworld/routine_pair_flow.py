"""Discrete placement prediction with two objects per categorical token."""
import torch
from torch import nn

from .routine_flow import RoutineForecaster, add_marginal_loss, draw_tokens, joint_loss


def pair_objects(condition, order):
    """Order the quartet into two adjacent pairs, permuting both axes of its relations."""
    unary, keys, reset, relations = condition
    rows = torch.arange(len(order), device=order.device)
    relations = relations[rows[:, None, None], order[:, :, None], order[:, None, :]]
    return unary[rows[:, None], order], keys[rows[:, None], order], reset, relations


def sample_order(condition, generator=None):
    n, q = condition[0].shape[:2]
    if q != 4:
        raise ValueError('Pair generation expects a quartet')
    return torch.rand(n, q, device=condition[0].device, generator=generator).argsort(-1)


def pack_pairs(bits):
    return 2 * bits[:, ::2] + bits[:, 1::2]


def unpack_pairs(pairs):
    bits = torch.stack((pairs // 2, pairs % 2), dim=-1)
    return bits.masked_fill((pairs == 4).unsqueeze(-1), 2).flatten(1)


class PairRoutineForecaster(RoutineForecaster):
    """Score the four possible placements of a pair using public inspection evidence."""

    def __init__(self, width, history, node_dim=48):
        super().__init__(width, history, node_dim)
        frame_width = max(4, width // 4)
        self.frame = nn.Sequential(nn.Linear(4, frame_width), nn.SiLU(), nn.Linear(frame_width, frame_width))
        self.pair_score = nn.Sequential(nn.Linear(width + frame_width + 1, width), nn.SiLU(), nn.Linear(width, 1))

    def encode(self, objects, furniture, history, support):
        return super().encode(objects, furniture, history, support), history

    def condition(self, latent, query, reset, *, periods=None):
        inventory, history = latent
        unary, keys, reset = super().condition(inventory, query, reset)
        rows = torch.arange(len(query), device=query.device)[:, None]
        # [house, object, alternative, time, (inspected, seen)]
        events = history[rows, query].unflatten(-1, (-1, 2))
        inspected = events[..., 0].amax(2)
        frame = self.frame(torch.cat((events, events.flip([2])), dim=-1))
        frame = frame - frame.mean(2, keepdim=True)
        scores = self.relation_scores(keys, frame, inspected, periods)
        # Separate the interaction from effects already in the single-object scores.
        scores = scores - scores.mean(-1, keepdim=True)
        scores = scores - scores.mean(-2, keepdim=True)
        return unary, keys, reset, scores

    def relation_scores(self, keys, frame, inspected, periods):
        overlap = torch.einsum('bit,bjt->bij', inspected, inspected)
        # No observation at a timestep gives an exact zero after centering.
        sync = torch.einsum('biatd,bjctd->bijacd', frame, frame)
        sync = sync / overlap.clamp_min(1)[..., None, None, None]
        common = keys[:, :, None, :, None, :] * keys[:, None, :, None, :, :]
        count = overlap.log1p()[..., None, None, None].expand_as(common[..., :1])
        return self.pair_score(torch.cat((common, sync, count), dim=-1)).squeeze(-1)

    def forward(self, condition, x, t):
        unary, keys, reset, relations = condition
        bits = unpack_pairs(x)
        n, q = bits.shape
        single = super().forward((unary, keys, reset), bits, t)
        # A sampled pair also supplies evidence for the remaining pair.
        index = bits.clamp_max(1)[:, None, :, None, None].expand(n, q, q, 2, 1)
        external = relations.gather(-1, index).squeeze(-1)
        members = torch.arange(q, device=x.device) // 2
        visible = (bits != 2)[:, None, :] & (members[:, None] != members[None, :])
        single = single + (external * visible[..., None]).sum(2)
        first = torch.arange(0, q, 2, device=x.device)
        scores = single[:, ::2, :, None] + single[:, 1::2, None, :] + relations[:, first, first + 1]
        # On the absorbing MASK path the endpoint of a revealed block is known.
        states = torch.arange(4, device=x.device)
        known = torch.zeros_like(scores.flatten(2)).masked_fill(x[..., None] != states, -1e9)
        return torch.where((x == 4)[..., None], scores.flatten(2), known)


def pair_objective(model, condition, y, soft, method, weight, *, jump_loss=None):
    order = sample_order(condition)
    paired = pair_objects(condition, order)
    bits = y.gather(1, order)
    target = pack_pairs(bits)
    logits = model(paired, torch.full_like(target, 4), torch.zeros(len(y), device=y.device))
    table = logits.unflatten(-1, (2, 2))
    unary = torch.stack((table.logsumexp(-1), table.logsumexp(-2)), dim=2).flatten(1, 2)
    soft = soft.gather(1, order[..., None].expand_as(soft))
    joint = (joint_loss(model, paired, target, method, 4) if jump_loss is None
             else jump_loss(model, paired, target, logits))
    return add_marginal_loss(joint, unary, bits, soft, weight)


def _paired_chunks(model, condition, samples, method, generator):
    if samples < 1:
        raise ValueError('Expected a positive sample count')
    for start in range(0, samples, 128):
        size = min(128, samples - start)
        expanded = tuple(value.repeat_interleave(size, dim=0) for value in condition)
        order = sample_order(expanded, generator)
        paired = pair_objects(expanded, order)
        blocks, reveals, times = draw_tokens(model, paired, method, 2, 4, generator=generator, return_path=True)
        yield paired, order, blocks, reveals, times, size


def _placements(blocks, order, size):
    bits = unpack_pairs(blocks)
    return torch.empty_like(bits).scatter_(1, order, bits).reshape(-1, size, 4).cpu()


@torch.no_grad()
def sample_pairs(model, condition, samples, method, *, generator=None):
    chunks = [_placements(blocks, order, size) for _, order, blocks, _, _, size
              in _paired_chunks(model, condition, samples, method, generator)]
    return torch.cat(chunks, dim=1).numpy()


SPARSE_MAX_PAIR_CHECKS = 1


def sparse_contexts(pair_counts):
    if pair_counts.ndim != 2 or pair_counts.shape[1] != 6:
        raise ValueError('Expected six public inspection counts per quartet')
    return (pair_counts <= SPARSE_MAX_PAIR_CHECKS).any(dim=1)


@torch.no_grad()
def sample_sparse_pairs(model, condition, samples, method, pair_counts, *, revision_generator, generator=None):
    """Return the original and revised draws. Only the first block is resampled in sparse contexts."""
    sparse = sparse_contexts(pair_counts)
    if len(sparse) != len(condition[0]) or sparse.device != condition[0].device:
        raise ValueError('Public inspection counts must match the conditioning batch')
    active_contexts = sparse.nonzero().flatten()
    original, revised = [], []
    for paired, order, blocks, reveals, times, size in _paired_chunks(model, condition, samples, method, generator):
        before = _placements(blocks, order, size)
        original.append(before)
        if active_contexts.numel() == 0:
            revised.append(before)
            continue
        offsets = torch.arange(size, device=blocks.device)
        active = (active_contexts[:, None] * size + offsets).flatten()
        first = reveals[active, 0]
        rows = torch.arange(len(active), device=blocks.device)
        masked = blocks[active]
        masked[rows, first] = 4
        # Evaluate a familiar one-visible-block context using its original second-jump time.
        t = times[active, 1] if method == 'flow' else times.new_full((len(active),), 0.5)
        logits = model(tuple(value[active] for value in paired), masked, t)[rows, first]
        blocks[active, first] = torch.multinomial(logits.softmax(-1), 1, generator=revision_generator)[:, 0]
        revised.append(_placements(blocks, order, size))
    return torch.cat(original, dim=1).numpy(), torch.cat(revised, dim=1).numpy()
