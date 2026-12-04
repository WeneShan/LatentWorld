"""General (Q, K) discrete flow, random-order AR, pairwise, and edge-gated relation memory models."""
import torch
from torch import nn
import torch.nn.functional as F

from .complex_data import role_history_k

MASK_TIME_MAX = 1.0 - 1e-4


def _center_relations_k(scores):
    """Zero self-edges and double-center each KxK pairwise potential table."""
    q = scores.shape[1]
    off_diag = ~torch.eye(q, dtype=torch.bool, device=scores.device)[None, :, :, None, None]
    scores = scores * off_diag
    scores = scores - scores.mean(-1, keepdim=True)
    scores = scores - scores.mean(-2, keepdim=True)
    return scores


class ComplexRoutineForecaster(nn.Module):
    """Single-object K-candidate forecaster supporting Discrete Flow Matching and Random-Order AR."""

    def __init__(self, width, history, k=4, node_dim=48):
        super().__init__()
        self.k = int(k)
        self.events = nn.Sequential(nn.Linear(4 * history, width), nn.SiLU(), nn.Linear(width, width))
        self.graph = nn.Linear(2 * node_dim, width)
        self.fusion = nn.LayerNorm(width)
        self.unary = nn.Sequential(nn.Linear(width + 1, width), nn.SiLU(), nn.Linear(width, 1))
        self.match = nn.Linear(width, width, bias=False)
        self.strength = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 1), nn.Softplus())

    def encode(self, objects, furniture, history, support):
        batch = torch.arange(len(objects), device=objects.device)[:, None, None]
        locations = furniture[batch, support]
        item = objects.unsqueeze(2).expand_as(locations)
        return self.fusion(self.graph(torch.cat((item, locations), -1)) + self.events(role_history_k(history)))

    def condition(self, latent, query, reset):
        rows = torch.arange(len(latent), device=latent.device)[:, None]
        h = latent[rows, query]
        flag = reset[:, None, None, None].expand(*h.shape[:3], 1)
        unary = self.unary(torch.cat((h, flag), -1)).squeeze(-1)
        keys = self.match(h - h.mean(2, keepdim=True))
        return unary, keys, reset

    def forward(self, condition, x, t, *, edge_gate=None):
        unary, keys, reset = condition
        n, q, _, d = keys.shape
        row = torch.arange(n, device=x.device)[:, None]
        obj = torch.arange(q, device=x.device)[None, :]
        values = keys[row, obj, x.clamp_max(self.k - 1)]
        evidence = (x != self.k)[:, None, :] & ~torch.eye(q, dtype=torch.bool, device=x.device)[None]
        interactions = torch.einsum('niad,njd->niaj', keys, values) / d**0.5
        if edge_gate is not None:
            interactions = interactions * edge_gate[:, :, None, :]
        change = (interactions * evidence[:, :, None]).sum(-1) / evidence.sum(-1, keepdim=True).clamp_min(1).sqrt()
        weight = self.strength(torch.stack((t, reset), -1))[:, :, None]
        return unary + weight * change


def add_marginal_loss_k(joint, unary, y, soft, weight):
    kl = F.kl_div(unary.log_softmax(-1), soft, reduction='none').sum(-1).mean()
    marginal = F.cross_entropy(unary.flatten(0, 1), y.flatten())
    return joint + marginal + weight * kl


def joint_loss_k(model, condition, y, method, mask):
    n, q = y.shape
    if method == 'flow':
        from flow_matching.loss import MixturePathGeneralizedKL
        from flow_matching.path import MixtureDiscreteProbPath
        from flow_matching.path.scheduler import PolynomialConvexScheduler

        path = MixtureDiscreteProbPath(PolynomialConvexScheduler(n=1.0))
        t = torch.rand(n, device=y.device) * MASK_TIME_MAX
        x = path.sample(torch.full_like(y, mask), y, t).x_t
        logits = F.pad(model(condition, x, t), (0, 1), value=-1e9)
        return MixturePathGeneralizedKL(path)(logits, y, x, t)
    if method == 'ar':
        order = torch.rand(n, q, device=y.device).argsort(-1)
        count = torch.randint(q, (n,), device=y.device)
        x = torch.where(order.argsort(-1) < count[:, None], y, mask)
        logits = model(condition, x, count.float() / q)
        rows = torch.arange(n, device=y.device)
        nxt = order[rows, count]
        return F.cross_entropy(logits[rows, nxt], y[rows, nxt])
    raise ValueError(method)


def objective_k(model, condition, y, soft, method, weight):
    mask = model.k
    unary = model(condition, torch.full_like(y, mask), torch.zeros(len(y), device=y.device))
    joint = joint_loss_k(model, condition, y, method, mask)
    return add_marginal_loss_k(joint, unary, y, soft, weight)


def draw_tokens_k(model, condition, method, tokens, mask, *, generator=None):
    n = len(condition[0])
    device = condition[0].device
    x = torch.full((n, tokens), mask, device=device, dtype=torch.long)
    rows = torch.arange(n, device=device)
    times, order = torch.rand(x.shape, device=device, generator=generator).sort(-1)
    for i in range(tokens):
        t = times[:, i] if method == 'flow' else times.new_full((n,), i / tokens)
        j = order[:, i]
        p = model(condition, x, t)[rows, j].softmax(-1)
        x[rows, j] = torch.multinomial(p, 1, generator=generator)[:, 0]
    return x


@torch.no_grad()
def sample_k(model, condition, samples, method, *, generator=None):
    n, q = condition[0].shape[:2]
    chunks = []
    for start in range(0, samples, 128):
        size = min(128, samples - start)
        cond = tuple(v.repeat_interleave(size, dim=0) for v in condition)
        x = draw_tokens_k(model, cond, method, q, model.k, generator=generator)
        chunks.append(x.reshape(n, size, q).cpu())
    return torch.cat(chunks, dim=1).numpy()


def pair_objects_k(condition, order):
    """Permute all per-object and pairwise tensors in condition according to random pair grouping `order`."""
    unary, keys, reset, relations = condition[:4]
    rows = torch.arange(len(order), device=order.device)
    perm_rel = relations[rows[:, None, None], order[:, :, None], order[:, None, :]]
    out = [unary[rows[:, None], order], keys[rows[:, None], order], reset, perm_rel]
    if len(condition) > 4:
        edge_gate = condition[4]
        out.append(edge_gate[rows[:, None, None], order[:, :, None], order[:, None, :]])
    return tuple(out)


def sample_order_k(condition, generator=None):
    n, q = condition[0].shape[:2]
    if q % 2 != 0:
        raise ValueError(f'Pair generation requires even Q, got {q}')
    return torch.rand(n, q, device=condition[0].device, generator=generator).argsort(-1)


def pack_pairs_k(alts, k):
    return k * alts[:, ::2] + alts[:, 1::2]


def unpack_pairs_k(pairs, k):
    mask_pair = k * k
    alts = torch.stack((pairs // k, pairs % k), dim=-1)
    return alts.masked_fill((pairs == mask_pair).unsqueeze(-1), k).flatten(1)


class ComplexPairForecaster(ComplexRoutineForecaster):
    """Ungated pairwise (K^2-state) relation forecaster for general even Q and K>=2."""

    def __init__(self, width, history, k=4, node_dim=48):
        super().__init__(width, history, k=k, node_dim=node_dim)
        frame_width = max(4, width // 4)
        self.frame = nn.Sequential(nn.Linear(4, frame_width), nn.SiLU(), nn.Linear(frame_width, frame_width))
        self.pair_score = nn.Sequential(nn.Linear(width + frame_width + 1, width), nn.SiLU(), nn.Linear(width, 1))

    def encode(self, objects, furniture, history, support):
        return super().encode(objects, furniture, history, support), history

    def _extract_frames(self, history, query):
        rows = torch.arange(len(query), device=query.device)[:, None]
        # [B, Q, K, T, 2]
        events = history[rows, query].unflatten(-1, (-1, 2))
        inspected = events[..., 0].amax(2)  # [B, Q, T]
        other_events = events.sum(dim=2, keepdim=True) - events
        frame = self.frame(torch.cat((events, other_events), dim=-1))
        frame = frame - frame.mean(2, keepdim=True)
        return frame, inspected

    def relation_scores(self, keys, frame, inspected):
        overlap = torch.einsum('nit,njt->nij', inspected, inspected)
        denom = overlap.clamp_min(1)[..., None, None, None]
        sync = torch.einsum('niatd,njctd->nijacd', frame, frame) / denom
        common = keys[:, :, None, :, None, :] * keys[:, None, :, None, :, :]
        count = overlap.log1p()[..., None, None, None].expand_as(common[..., :1])
        return _center_relations_k(self.pair_score(torch.cat((common, sync, count), dim=-1)).squeeze(-1))

    def condition(self, latent, query, reset):
        inventory, history = latent
        unary, keys, reset = super().condition(inventory, query, reset)
        frame, inspected = self._extract_frames(history, query)
        scores = self.relation_scores(keys, frame, inspected)
        return unary, keys, reset, scores

    def forward(self, condition, x, t):
        unary, keys, reset, relations = condition[:4]
        edge_gate = condition[4] if len(condition) > 4 else None
        k = self.k
        mask_pair = k * k
        alts = unpack_pairs_k(x, k)
        n, q = alts.shape
        single = super().forward((unary, keys, reset), alts, t, edge_gate=edge_gate)
        index = alts.clamp_max(k - 1)[:, None, :, None, None].expand(n, q, q, k, 1)
        external = relations.gather(-1, index).squeeze(-1)
        members = torch.arange(q, device=x.device) // 2
        visible = (alts != k)[:, None, :] & (members[:, None] != members[None, :])
        single = single + (external * visible[..., None]).sum(2)
        first = torch.arange(0, q, 2, device=x.device)
        scores = single[:, ::2, :, None] + single[:, 1::2, None, :] + relations[:, first, first + 1]
        states = torch.arange(mask_pair, device=x.device)
        known = torch.zeros_like(scores.flatten(2)).masked_fill(x[..., None] != states, -1e9)
        return torch.where((x == mask_pair)[..., None], scores.flatten(2), known)


class ComplexEdgeGatedPairForecaster(ComplexPairForecaster):
    """Per-edge coupling-gated relation memory with temporal dispersion, 2-hop propagation, and trace triangle consistency."""

    def __init__(self, width, history, k=4, node_dim=48):
        super().__init__(width, history, k=k, node_dim=node_dim)
        frame_width = max(4, width // 4)
        self.pair_score = nn.Sequential(
            nn.Linear(width + 2 * frame_width + 1, width),
            nn.SiLU(),
            nn.Linear(width, 1),
        )
        self.hop2_temp = nn.Parameter(torch.tensor(0.5))
        self.hop2_gate = nn.Sequential(
            nn.Linear(4, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
            nn.Softplus(),
        )
        self.edge_gate_net = nn.Sequential(
            nn.Linear(13, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.edge_gate_net[-1].bias)

    def _relations_and_edge_gate(self, keys, frame, inspected, reset):
        n, q = keys.shape[:2]
        k = self.k
        device = keys.device
        overlap = torch.einsum('nit,njt->nij', inspected, inspected)
        denom = overlap.clamp_min(1)[..., None, None, None]
        multi = (overlap > 1).to(frame.dtype)

        sync = torch.einsum('niatd,njctd->nijacd', frame, frame) / denom
        sync_sq = torch.einsum('niatd,njctd->nijacd', frame.square(), frame.square()) / denom
        sync_var = (sync_sq - sync.square()).clamp_min(0.0)
        sync_std = (torch.sqrt(sync_var + 1e-6) - 1e-3) * multi[..., None, None, None]

        common = keys[:, :, None, :, None, :] * keys[:, None, :, None, :, :]
        count = overlap.log1p()[..., None, None, None].expand_as(common[..., :1])
        raw_scores = _center_relations_k(
            self.pair_score(torch.cat((common, sync, sync_std, count), dim=-1)).squeeze(-1)
        )

        # Scale-invariant and S_K-invariant per-pair temporal consistency & contradiction.
        unit = F.normalize(frame, dim=-1, eps=1e-6) * inspected[:, :, None, :, None]
        c_t = torch.einsum('niatd,njctd->nijact', unit, unit)
        denom_pair = overlap.clamp_min(1)[..., None, None]
        c_mean = c_t.sum(-1) / denom_pair
        c_sq = c_t.square().sum(-1) / denom_pair
        c_abs = c_mean.abs().mean(dim=(-2, -1)) * (overlap > 0).to(c_mean.dtype)
        c_disp = (torch.sqrt((c_sq - c_mean.square()).clamp_min(0.0) + 1e-6) - 1e-3).mean(dim=(-2, -1)) * multi

        # Equivariant 2-hop transitive propagation across all intermediate objects in the group.
        scale = F.softplus(self.hop2_temp) + 0.25
        edge_belief = torch.tanh(raw_scores / scale)
        if q > 2:
            hop2 = torch.einsum('nikam,nkjmc->nijac', edge_belief, edge_belief) / (k * (q - 2))
            hop2 = _center_relations_k(hop2)
            # Exact S_K-invariant 3-cycle matrix trace per triangle (i, j, m).
            tri_3 = torch.einsum('nimab,nmjbc,njica->nijm', edge_belief, edge_belief, edge_belief) / k
            tri_mean = tri_3.sum(-1) / (q - 2)
            eye_q = torch.eye(q, dtype=torch.bool, device=device)
            invalid_m = eye_q[:, None, :] | eye_q[None, :, :]
            tri_min = tri_3.masked_fill(invalid_m[None], 1e6).amin(-1)
            tri_min = tri_min.masked_fill(eye_q[None], 0.0)
        else:
            hop2 = torch.zeros_like(raw_scores)
            tri_mean = raw_scores.new_zeros(n, q, q)
            tri_min = tri_mean

        raw_mag = raw_scores.abs().mean(dim=(-2, -1))
        hop2_mag = hop2.abs().mean(dim=(-2, -1))
        hop2_feats = torch.stack((overlap.log1p(), raw_mag, hop2_mag, c_disp), dim=-1)
        hop2_w = self.hop2_gate(hop2_feats).squeeze(-1)
        propagated = _center_relations_k(raw_scores + hop2_w[..., None, None] * hop2)

        # Group-level context summaries over all unordered off-diagonal pairs.
        left, right = torch.triu_indices(q, q, offset=1, device=device)
        ctx_mag = raw_mag[:, left, right].mean(-1)[:, None, None].expand(n, q, q)
        ctx_disp_mean = c_disp[:, left, right].mean(-1)[:, None, None].expand(n, q, q)
        ctx_disp_max = c_disp[:, left, right].amax(-1)[:, None, None].expand(n, q, q)
        ctx_tri = tri_mean[:, left, right].mean(-1)[:, None, None].expand(n, q, q)
        ctx_reset = reset[:, None, None].expand(n, q, q)

        edge_feats = torch.stack(
            (
                raw_mag,
                hop2_mag,
                c_abs,
                c_disp,
                overlap.log1p(),
                multi,
                tri_mean,
                tri_min,
                ctx_mag,
                ctx_disp_mean,
                ctx_disp_max,
                ctx_tri,
                ctx_reset,
            ),
            dim=-1,
        )
        raw_gate = torch.sigmoid(self.edge_gate_net(edge_feats).squeeze(-1))
        off_diag = ~torch.eye(q, dtype=torch.bool, device=device)[None]
        edge_gate = 0.5 * (raw_gate + raw_gate.transpose(1, 2)) * off_diag
        return propagated, edge_gate

    def condition(self, latent, query, reset):
        inventory, history = latent
        unary, keys, reset = super(ComplexPairForecaster, self).condition(inventory, query, reset)
        frame, inspected = self._extract_frames(history, query)
        propagated, edge_gate = self._relations_and_edge_gate(keys, frame, inspected, reset)
        gated_relations = propagated * edge_gate[..., None, None]
        return unary, keys, reset, gated_relations, edge_gate

    @torch.no_grad()
    def edge_gate_matrix(self, latent, query, reset):
        """Return symmetric [B, Q, Q] learned per-edge coupling gate values in (0, 1)."""
        inventory, history = latent
        _, keys, reset = super(ComplexPairForecaster, self).condition(inventory, query, reset)
        frame, inspected = self._extract_frames(history, query)
        _, edge_gate = self._relations_and_edge_gate(keys, frame, inspected, reset)
        return edge_gate


def pair_objective_k(model, condition, y, soft, method, weight):
    k = model.k
    mask_pair = k * k
    order = sample_order_k(condition)
    paired = pair_objects_k(condition, order)
    alts = y.gather(1, order)
    target = pack_pairs_k(alts, k)
    logits = model(paired, torch.full_like(target, mask_pair), torch.zeros(len(y), device=y.device))
    table = logits.unflatten(-1, (k, k))
    unary = torch.stack((table.logsumexp(-1), table.logsumexp(-2)), dim=2).flatten(1, 2)
    soft_ord = soft.gather(1, order[..., None].expand_as(soft))
    joint = joint_loss_k(model, paired, target, method, mask_pair)
    return add_marginal_loss_k(joint, unary, alts, soft_ord, weight)


@torch.no_grad()
def sample_pairs_k(model, condition, samples, method, *, generator=None):
    k = model.k
    mask_pair = k * k
    n, q = condition[0].shape[:2]
    chunks = []
    for start in range(0, samples, 128):
        size = min(128, samples - start)
        expanded = tuple(v.repeat_interleave(size, dim=0) for v in condition)
        order = sample_order_k(expanded, generator)
        paired = pair_objects_k(expanded, order)
        blocks = draw_tokens_k(model, paired, method, q // 2, mask_pair, generator=generator)
        alts = unpack_pairs_k(blocks, k)
        restored = torch.empty_like(alts).scatter_(1, order, alts).reshape(n, size, q).cpu()
        chunks.append(restored)
    return torch.cat(chunks, dim=1).numpy()
