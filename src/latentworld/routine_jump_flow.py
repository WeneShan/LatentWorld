"""Continuous-time MASK flows with single-pair and simultaneous quartet jumps."""
import torch
import torch.nn.functional as F

from .routine_flow import MASK_TIME_MAX, draw_tokens
from .routine_pair_flow import pair_objects, sample_order, unpack_pairs


COMMON_JUMP_PROBABILITY = 0.5


def event_loss(model, condition, target, empty_logits):
    """Integrate mask counts out of the original two-block linear-path generalized KL."""
    rows = torch.arange(len(target), device=target.device)
    visible = torch.randint(2, (len(target),), device=target.device)
    partial = torch.full_like(target, 4)
    partial[rows, visible] = target[rows, visible]
    # Conditional density of the second transition before the cutoff T is 2t/T².
    t = MASK_TIME_MAX * torch.rand(len(target), device=target.device).sqrt()
    second_logits = model(condition, partial, t)[rows, 1 - visible]
    first_loss = F.cross_entropy(empty_logits.flatten(0, 1), target.flatten())
    second_loss = F.cross_entropy(second_logits, target[rows, 1 - visible])
    second_weight = MASK_TIME_MAX / 2
    return (1 - second_weight) * first_loss + second_weight * second_loss


def quartet_logits(condition):
    """Scores of all 16 endpoints in binary order using the existing learned potentials."""
    unary, _, _, relations = condition
    if unary.shape[1:] != (4, 2):
        raise ValueError('A common jump needs four objects with two candidate locations each')
    objects = torch.arange(4, device=unary.device)
    indices = torch.arange(16, device=unary.device)
    bits = (indices[:, None] >> (3 - objects)) & 1
    left, right = torch.triu_indices(4, 4, offset=1, device=unary.device)
    single = unary[:, objects, bits].sum(-1)
    edges = relations[:, left, right, bits[:, left], bits[:, right]].sum(-1)
    return single + edges


def coupled_event_loss(model, condition, target, empty_logits):
    separate = event_loss(model, condition, target, empty_logits)
    joint = F.cross_entropy(quartet_logits(condition), 4 * target[:, 0] + target[:, 1])
    # Each independent-clock trajectory makes two jumps, each common-clock trajectory one.
    alpha = COMMON_JUMP_PROBABILITY
    return (2 * (1 - alpha) * separate + alpha * joint) / (2 - alpha)


def _endpoint_bits(ids):
    shifts = torch.arange(3, -1, -1, device=ids.device)
    return (ids[..., None] >> shifts) & 1


@torch.no_grad()
def sample_common(model, condition, samples, method, *, generator=None):
    """Direct joint-mark readout of the same checkpoint for an inference-only control."""
    prob = quartet_logits(condition).softmax(-1)
    ids = torch.multinomial(prob, samples, replacement=True, generator=generator)
    return _endpoint_bits(ids).cpu().numpy()


@torch.no_grad()
def sample_coupled(model, condition, samples, method, *, generator=None, return_separate_counts=False):
    """With probability alpha both pairs share one clock, otherwise both clocks are independent."""
    if method != 'flow' or samples < 1:
        raise ValueError('Expected a positive number of coupled Flow samples')
    batch = len(condition[0])
    device = condition[0].device
    prob = quartet_logits(condition).softmax(-1)
    chunks = []
    separate_counts = torch.zeros(batch, dtype=torch.long, device=device)
    for start in range(0, samples, 128):
        size = min(128, samples - start)
        # The common clock is Uniform(0,1). Its mark law is time-independent,
        # so endpoint-only sampling integrates the clock time out exactly.
        separate = torch.rand(batch, size, device=device, generator=generator) >= COMMON_JUMP_PROBABILITY
        separate_counts += separate.sum(1)
        house, draw = separate.nonzero(as_tuple=True)
        endpoints = torch.empty(batch, size, 4, dtype=torch.long, device=device)
        common_house, common_draw = (~separate).nonzero(as_tuple=True)
        if len(common_house):
            joint = torch.multinomial(prob[common_house], 1, generator=generator)
            endpoints[common_house, common_draw] = _endpoint_bits(joint[:, 0])
        if len(house):
            selected = tuple(value[house] for value in condition)
            order = sample_order(selected, generator)
            paired = pair_objects(selected, order)
            blocks = draw_tokens(model, paired, 'flow', 2, 4, generator=generator)
            bits = unpack_pairs(blocks)
            endpoints[house, draw] = torch.empty_like(bits).scatter_(1, order, bits)
        chunks.append(endpoints.cpu())
    draws = torch.cat(chunks, dim=1).numpy()
    return (draws, separate_counts.cpu().tolist()) if return_separate_counts else draws
