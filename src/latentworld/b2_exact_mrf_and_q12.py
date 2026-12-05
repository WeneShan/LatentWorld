"""B2 pairwise conditional MRFs, dense Q6 training and memory-bounded exact inference."""
from typing import NamedTuple

import torch
from torch.nn import functional as F

from .blind_routine_flow import CleanSelectiveForecaster, _blind_effective_overlap
from .complex_flow import _center_relations_k
from .complex_v4_flow import _direct_edge_features


class MRFPotentials(NamedTuple):
    unary: torch.Tensor  # [B,Q,K]
    pair: torch.Tensor   # [B,Q,Q,K,K], already multiplied by the final gate
    gate: torch.Tensor   # [B,Q,Q]


def state_digits(indices, q, k):
    """Least-significant object first, matching extended_metrics.encode_digits."""
    powers = k ** torch.arange(q, device=indices.device)
    return torch.div(indices[:, None], powers, rounding_mode='floor') % k


def state_ids(slots, k):
    powers = k ** torch.arange(slots.shape[-1], device=slots.device)
    return (slots.long() * powers).sum(-1)


def design_matrix(q, k, *, device=None, dtype=torch.float32):
    """One indicator per selected unary and unordered pair, with row x encoded in base K."""
    if not 1 <= q <= 6 or not 2 <= k <= 4:
        raise ValueError('Dense design is limited to Q <= 6, K <= 4; use streaming at larger sizes')
    digits = state_digits(torch.arange(k**q, device=device), q, k)
    ij = torch.triu_indices(q, q, 1, device=device)
    u = torch.arange(q, device=device) * k + digits
    pairs = digits[:, ij[0]] * k + digits[:, ij[1]]
    pairs += q*k + torch.arange(ij.shape[1], device=device) * k**2
    design = torch.zeros(k**q, q*k + ij.shape[1]*k*k, device=device, dtype=dtype)
    return design.scatter_(1, torch.cat((u, pairs), dim=1), 1.)


def gauge_pair(pair):
    """Symmetric undirected potentials in the zero row/column sum gauge."""
    undirected = .5 * (pair + pair.transpose(1, 2).transpose(3, 4))
    return _center_relations_k(undirected)


def exact_logits(pot, design):
    q = pot.unary.shape[1]
    i, j = torch.triu_indices(q, q, 1, device=pot.unary.device)
    theta = torch.cat((pot.unary.flatten(1), pot.pair[:, i, j].flatten(1)), dim=1)
    return theta @ design.T


class ExactPairwiseMRF(CleanSelectiveForecaster):
    """The blind SRF context encoder with an exactly normalized pairwise readout."""
    def __init__(self, width, history, *, selective, k=4):
        super().__init__(width, history, k=k)
        # Flow's iterative update strength is not part of the MRF energy.
        del self.strength
        self.selective = selective
        if not selective:
            # Start from the same network initializer so all shared parameters match.
            del self.pre_gate_net, self.edge_gate_net
        self.register_buffer('q6_design', design_matrix(6, k), persistent=False)

    def _relations_and_edge_gate(self, keys, frame, inspected):
        if self.selective:
            return super()._relations_and_edge_gate(keys, frame, inspected)
        q = keys.shape[1]
        off = ~torch.eye(q, device=keys.device, dtype=torch.bool)
        overlap = inspected @ inspected.transpose(1, 2)
        n_eff = _blind_effective_overlap(inspected, self.logit_hazard.sigmoid().clamp(.01, .95))
        raw, magnitude, _, dispersion, has_overlap, _ = _direct_edge_features(
            self.pair_score, keys, frame, inspected, overlap, n_eff)
        pre = has_overlap * off
        first = pre[..., None, None] * raw
        belief = pre[..., None, None] * (raw / (F.softplus(self.hop2_temp) + .25)).tanh()
        hop = torch.zeros_like(raw)
        if q > 2:
            hop = _center_relations_k(torch.einsum('nikam,nkjmc->nijac', belief, belief) / (q-2))
        weight = self.hop2_gate(torch.stack((n_eff.log1p(), magnitude * pre, hop.abs().mean((-1,-2)),
                                             dispersion), dim=-1))
        return _center_relations_k(first + weight.unsqueeze(-1) * hop), off.expand_as(pre).to(keys.dtype)

    def condition(self, latent, query):
        # CleanSelectiveForecaster.condition applies its learned/fixed final gate exactly once.
        unary, _, _, weighted_relations, gate = super().condition(latent, query)
        return MRFPotentials(unary, gauge_pair(weighted_relations), gate)

    def forward(self, pot):
        if pot.unary.shape[1] != 6:
            raise ValueError('Training readout uses Q=6; use streaming for other query sizes')
        return exact_logits(pot, self.q6_design)

    def objective(self, pot, truth):
        logits = self(pot)
        nll = (logits.logsumexp(-1) - logits.gather(1, state_ids(truth, self.k)[:, None]).squeeze(1)).mean()
        if self.selective:
            off = ~torch.eye(6, device=logits.device, dtype=torch.bool)
            return nll + .02 * pot.gate[:, off].mean()
        return nll


class StreamingEnumeration:
    """Exact enumeration for a single query, with O(chunk_size * Q²) working memory."""
    def __init__(self, pot, *, chunk_size=65536):
        if pot.unary.shape[0] != 1 or chunk_size <= 0:
            raise ValueError('Streaming profiling expects one query and positive chunk size')
        self.unary = pot.unary[0]
        self.q, self.k = self.unary.shape
        self.device = self.unary.device
        self.chunk_size = int(chunk_size)
        self.count = self.k ** self.q
        self.i, self.j = torch.triu_indices(self.q, self.q, 1, device=self.device)
        self.pair = pot.pair[0, self.i, self.j].flatten()
        self.offset = torch.arange(len(self.i), device=self.device) * self.k**2
        self.objects = torch.arange(self.q, device=self.device)

    def scores(self, start):
        end = min(start+self.chunk_size, self.count)
        ids = torch.arange(start, end, device=self.device)
        digits = state_digits(ids, self.q, self.k)
        logits = self.unary[self.objects, digits].sum(1)
        # Block the pair gathers as well as the configurations. Never allocate
        # a [4^Q,D] feature table or a tensor of 1024 copies of the state space.
        for a in range(0, len(self.i), 8):
            block = slice(a, a+8)
            offsets = self.offset[block] + digits[:, self.i[block]] * self.k + digits[:, self.j[block]]
            logits = logits + self.pair[offsets].sum(1)
        return logits

    @torch.no_grad()
    def chunk_partitions(self):
        return torch.stack([self.scores(start).logsumexp(0) for start in range(0, self.count, self.chunk_size)])

    def log_z(self):
        return self.chunk_partitions().logsumexp(0)

    @torch.no_grad()
    def sample(self, count, *, generator):
        """Sample a chunk by its exact partition, then sample conditional states within each drawn chunk."""
        if count < 1:
            raise ValueError('Expected a positive sample count')
        masses = self.chunk_partitions()
        chunk = torch.multinomial(masses.softmax(0), count, replacement=True, generator=generator)
        ids = torch.empty(count, device=self.device, dtype=torch.long)
        for c in chunk.unique().tolist():
            rows = (chunk == c).nonzero().flatten()
            start = c * self.chunk_size
            ids[rows] = start + torch.multinomial(self.scores(start).softmax(0), len(rows),
                                                   replacement=True, generator=generator)
        return state_digits(ids, self.q, self.k)
