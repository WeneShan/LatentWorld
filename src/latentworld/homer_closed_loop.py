"""External HOMER+ (CoRL 2023) longitudinal forecasting and closed-loop travel-budgeted search."""
from itertools import combinations, permutations
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .active_search import _pair_counts, permute_marginals_exact
from .blind_routine_flow import _blind_effective_overlap
from .complex_flow import (
    ComplexRoutineForecaster, draw_tokens_k, joint_loss_k, pack_pairs_k,
    sample_k, sample_order_k, unpack_pairs_k,
)
from .complex_graphical import _kruskal_forest

ROOMS = ('bathroom', 'bedroom', 'dining_room', 'home_office', 'outside')
TRAVEL_BUDGETS = (15, 20, 25, 30, 35)


def _resolve_static_parents(edges, static_indices):
    parents = edges.argmax(axis=-1).astype(np.int64, copy=True)
    static_arr = np.asarray(sorted(static_indices), dtype=np.int64)
    for _ in range(6):
        mask = ~np.isin(parents, static_arr)
        if not mask.any():
            break
        rows = np.broadcast_to(np.arange(parents.shape[0])[:, None], parents.shape)
        parents[mask] = parents[rows[mask], parents[mask]]
    return parents


def _compute_nmi_matrix(states):
    """Normalized mutual information [M, M] across flattened training snapshots [N_steps, M]."""
    n_steps, m = states.shape
    ent = np.zeros(m, dtype=np.float64)
    for i in range(m):
        _, c = np.unique(states[:, i], return_counts=True)
        p = c / n_steps
        ent[i] = -(p * np.log(p + 1e-12)).sum()
    nmi = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        for j in range(i + 1, m):
            _, c = np.unique(states[:, i] * 1024 + states[:, j], return_counts=True)
            pij = c / n_steps
            hij = -(pij * np.log(pij + 1e-12)).sum()
            mi = max(0.0, ent[i] + ent[j] - hij)
            denom = max(ent[i] + ent[j], 1e-12)
            nmi[i, j] = nmi[j, i] = min(1.0, 2.0 * mi / denom)
    return nmi


def _build_floorplan_metrics(hdir, node_ids, node_classes, static_ids, static_list):
    data0 = json.loads((hdir / 'routines_train' / '000.json').read_text())
    graphs0 = data0['graphs'] if isinstance(data0, dict) and 'graphs' in data0 else data0
    id_to_room = {}
    close_pairs = set()
    for g in graphs0:
        rooms = {n['id']: n['class_name'] for n in g['nodes'] if n.get('category') == 'Rooms'}
        for n in g['nodes']:
            if n.get('category') == 'Rooms':
                id_to_room[n['id']] = n['class_name']
        for e in g['edges']:
            rel, fr, to = e['relation_type'], e['from_id'], e['to_id']
            if rel == 'INSIDE' and to in rooms:
                id_to_room.setdefault(fr, rooms[to])
            if rel == 'CLOSE' and fr in static_ids and to in static_ids:
                close_pairs.add((min(fr, to), max(fr, to)))
    for idx, nid in enumerate(node_ids):
        if node_classes[idx] in ROOMS:
            id_to_room.setdefault(nid, node_classes[idx])

    n_s = len(static_list)
    n_rooms = len(ROOMS)
    n_all = n_s + n_rooms + 1
    hub_idx = n_all - 1
    dist = np.full((n_all, n_all), 1e6, dtype=np.float64)
    np.fill_diagonal(dist, 0.0)

    nid_to_pos = {node_ids[idx]: pos for pos, idx in enumerate(static_list)}
    rec_rooms = []
    rec_labels = []
    close_deg = np.zeros(n_s, dtype=np.float32)

    for r_i in range(n_rooms):
        rc = n_s + r_i
        dist[rc, hub_idx] = dist[hub_idx, rc] = 3.5

    for pos, idx in enumerate(static_list):
        nid = node_ids[idx]
        rm = id_to_room[nid]
        rec_rooms.append(rm)
        cls = node_classes[idx]
        rec_labels.append(f'{cls}@{rm}#{nid}')
        rc = n_s + ROOMS.index(rm)
        w = 0.0 if cls == rm else 1.75
        dist[pos, rc] = dist[rc, pos] = min(dist[pos, rc], w)

    for a_nid, b_nid in close_pairs:
        if a_nid in nid_to_pos and b_nid in nid_to_pos:
            pa, pb = nid_to_pos[a_nid], nid_to_pos[b_nid]
            if id_to_room[a_nid] == id_to_room[b_nid]:
                dist[pa, pb] = dist[pb, pa] = min(dist[pa, pb], 1.5)
                close_deg[pa] += 1.0
                close_deg[pb] += 1.0

    for k in range(n_all):
        dist = np.minimum(dist, dist[:, [k]] + dist[[k], :])

    return dict(
        dist=dist,
        hub_idx=hub_idx,
        num_receptacles=n_s,
        rec_rooms=rec_rooms,
        rec_labels=rec_labels + [f'center@{r}' for r in ROOMS] + ['hallway_hub'],
        close_deg=close_deg,
    )


def _simulate_patrol_split(day_parents, support, valid_alt, n_receptacles, patrol_per_step, split_seed):
    """Simulate a query-independent robot patrol visiting `patrol_per_step` static receptacles per 10-min step."""
    n_days, n_steps, m = day_parents.shape
    k = support.shape[1]
    history = np.zeros((n_days, n_steps, m, k, 2), dtype=np.float32)
    for d in range(n_days):
        rng = np.random.default_rng([split_seed, d, 701])
        for s in range(n_steps):
            patrolled = rng.choice(n_receptacles, size=min(patrol_per_step, n_receptacles), replace=False)
            insp = np.isin(support, patrolled) & valid_alt
            true_rec = day_parents[d, s][:, None]
            seen = insp & (support == true_rec)
            history[d, s, :, :, 0] = insp
            history[d, s, :, :, 1] = seen
    return history


def load_homer_household(root, household, *, train_days=55, k_max=4, patrol_per_step=3):
    """Load chronological train/val/test splits, floorplan metric graph, embeddings, and patrol streams."""
    hdir = Path(root) / household
    common = json.loads((hdir / 'processed_seqLM_coarse' / 'common_data.json').read_text())
    node_ids = common['node_ids']
    node_classes = common['node_classes']
    static_ids = set(common['static_nodes'])
    static_indices = {i for i, nid in enumerate(node_ids) if nid in static_ids and nid != -1}

    def _load_pts(pts):
        days = []
        for p in pts:
            obj = torch.load(p, map_location='cpu', weights_only=False)
            edges = obj['edges'].numpy() if torch.is_tensor(obj['edges']) else np.asarray(obj['edges'])
            days.append(_resolve_static_parents(edges, static_indices))
        return np.stack(days)

    train_pts = sorted((hdir / 'processed_seqLM_coarse' / 'train').glob('*.pt'), key=lambda p: int(p.stem))
    test_pts = sorted((hdir / 'processed_seqLM_coarse' / 'test').glob('*.pt'), key=lambda p: int(p.stem))
    if len(train_pts) <= train_days or len(test_pts) == 0:
        raise ValueError(f'Unexpected HOMER+ split counts in {hdir}: train={len(train_pts)}, test={len(test_pts)}')

    raw_train_all = _load_pts(train_pts)
    raw_tr = raw_train_all[:train_days]
    raw_va = raw_train_all[train_days:]
    raw_te = _load_pts(test_pts)

    # Include all household static receptacles so even out-of-support held-out truths map to a physical receptacle.
    dyn_nodes = []
    raw_supports = []
    for i, nid in enumerate(node_ids):
        if nid == -1 or i in static_indices:
            continue
        vals, cnts = np.unique(raw_tr[:, :, i], return_counts=True)
        vals = vals[np.argsort(-cnts)]
        if len(vals) >= 2:
            if len(vals) > k_max:
                vals = vals[:k_max]
            dyn_nodes.append(i)
            raw_supports.append(vals)

    used_static = set()
    for vals in raw_supports:
        used_static.update(vals.tolist())
    # Also include any static receptacle observed in val/test for dynamic nodes so physical fallback is exact.
    for arr in (raw_va, raw_te):
        for v in np.unique(arr[:, :, dyn_nodes]):
            if int(v) in static_indices:
                used_static.add(int(v))

    static_list = sorted(used_static)
    static_pos = {idx: pos for pos, idx in enumerate(static_list)}
    m = len(dyn_nodes)
    support = np.zeros((m, k_max), dtype=np.int64)
    valid_alt = np.zeros((m, k_max), dtype=bool)
    k_counts = np.zeros(m, dtype=np.int64)
    for j, vals in enumerate(raw_supports):
        mapped = [static_pos[v] for v in vals]
        kj = len(mapped)
        k_counts[j] = kj
        support[j, :kj] = mapped
        support[j, kj:] = mapped[0]
        valid_alt[j, :kj] = True

    def _convert_split(raw_days):
        sub = raw_days[:, :, dyn_nodes]
        rec_state = np.full(sub.shape, -1, dtype=np.int64)
        for node_idx, pos in static_pos.items():
            rec_state[sub == node_idx] = pos
        if (rec_state < 0).any():
            raise RuntimeError('Failed to resolve dynamic object parent to static receptacle')
        slot_state = np.full(sub.shape, -1, dtype=np.int64)
        for a in range(k_max):
            hit = valid_alt[None, None, :, a] & (rec_state == support[None, None, :, a])
            slot_state[hit] = a
        return rec_state, slot_state

    tr_rec, tr_slot = _convert_split(raw_tr)
    va_rec, va_slot = _convert_split(raw_va)
    te_rec, te_slot = _convert_split(raw_te)

    floorplan = _build_floorplan_metrics(hdir, node_ids, node_classes, static_ids, static_list)
    emb_raw = torch.load(hdir / 'processed_seqLM_coarse' / 'common_embedding_map.pt',
                         map_location='cpu', weights_only=False)['objects']

    obj_emb = np.stack([emb_raw[idx].float().numpy() for idx in dyn_nodes]).astype(np.float32)
    obj_emb /= np.linalg.norm(obj_emb, axis=-1, keepdims=True).clip(min=1e-6)

    rec_sem = np.stack([emb_raw[idx].float().numpy() for idx in static_list]).astype(np.float32)
    rec_sem /= np.linalg.norm(rec_sem, axis=-1, keepdims=True).clip(min=1e-6)
    room_onehot = np.zeros((len(static_list), len(ROOMS)), dtype=np.float32)
    is_floor = np.zeros((len(static_list), 1), dtype=np.float32)
    for pos, (idx, rm) in enumerate(zip(static_list, floorplan['rec_rooms'])):
        room_onehot[pos, ROOMS.index(rm)] = 1.0
        if node_classes[idx] == rm:
            is_floor[pos, 0] = 1.0
    d_rec = floorplan['dist'][:len(static_list), :len(static_list)]
    spatial_extra = np.column_stack([
        floorplan['dist'][:len(static_list), floorplan['hub_idx']] / 10.0,
        floorplan['close_deg'] / 5.0,
        d_rec.mean(axis=1) / 10.0,
        is_floor[:, 0],
    ]).astype(np.float32)
    rec_emb = np.concatenate([rec_sem, room_onehot, spatial_extra], axis=-1).astype(np.float32)

    nmi = _compute_nmi_matrix(tr_rec.reshape(-1, m))
    max_nmi = nmi.max(axis=1)
    coupled_pool = np.flatnonzero(max_nmi >= 0.25)
    indep_pool = np.flatnonzero(max_nmi < 0.12)
    if len(coupled_pool) < 6 or len(indep_pool) < 2:
        raise ValueError(f'{household} lacks sufficient train-NMI coupled/independent pools')

    # Training-only time-of-day displacement rate (strictly blind to val/test).
    train_step_activity = (tr_slot > 0).mean(axis=(0, 2))

    hh_tag = {'HouseholdA': 11, 'HouseholdB': 22, 'HouseholdC': 33}.get(household, 99)
    splits = {
        'train': dict(
            rec=tr_rec, slot=tr_slot,
            history=_simulate_patrol_split(tr_rec, support, valid_alt, len(static_list), patrol_per_step, hh_tag * 10 + 1),
        ),
        'val': dict(
            rec=va_rec, slot=va_slot,
            history=_simulate_patrol_split(va_rec, support, valid_alt, len(static_list), patrol_per_step, hh_tag * 10 + 2),
        ),
        'test': dict(
            rec=te_rec, slot=te_slot,
            history=_simulate_patrol_split(te_rec, support, valid_alt, len(static_list), patrol_per_step, hh_tag * 10 + 3),
        ),
    }

    return dict(
        household=household,
        k_max=k_max,
        num_objects=m,
        num_receptacles=len(static_list),
        object_names=[f'{node_classes[i]}#{node_ids[i]}' for i in dyn_nodes],
        object_classes=[node_classes[i] for i in dyn_nodes],
        support=support,
        valid_alt=valid_alt,
        k_counts=k_counts,
        obj_emb=obj_emb,
        rec_emb=rec_emb,
        nmi=nmi,
        coupled_pool=coupled_pool,
        indep_pool=indep_pool,
        train_step_activity=train_step_activity,
        floorplan=floorplan,
        splits=splits,
    )


def build_eval_episodes(data, split_name, *, per_day_per_family=6, q=6, min_step=18, seed=2026):
    """Construct held-out episodes strictly from train-defined pools and train activity profile (0% truth leakage)."""
    split = data['splits'][split_name]
    n_days, n_steps, m = split['slot'].shape
    nmi = data['nmi']
    coupled_pool = data['coupled_pool']
    indep_pool = data['indep_pool']

    # Select candidate evaluation times strictly from training-set routine activity profile (never reading val/test).
    act = data['train_step_activity'][min_step:n_steps]
    weights = np.clip(act, 1e-3, None)
    step_probs = weights / weights.sum()
    step_grid = np.arange(min_step, n_steps, dtype=np.int64)

    rng = np.random.default_rng([seed, sum(ord(c) for c in data['household']), sum(ord(c) for c in split_name)])
    all_objs = np.arange(m, dtype=np.int64)
    episodes = []

    for day in range(n_days):
        for family in ('coupled', 'mixed', 'general'):
            built = 0
            attempts = 0
            while built < per_day_per_family:
                attempts += 1
                if attempts > 2000:
                    raise RuntimeError(f"Failed to build quota for {data['household']} {split_name} day={day} {family}")
                t = int(rng.choice(step_grid, p=step_probs))
                if family == 'coupled':
                    anchor = int(rng.choice(coupled_pool))
                    partners = sorted([int(j) for j in coupled_pool if int(j) != anchor],
                                      key=lambda j: (-nmi[anchor, j], j))
                    top_pool = np.array(partners[:min(len(partners), 12)], dtype=np.int64)
                    query = np.concatenate([[anchor], rng.choice(top_pool, size=q - 1, replace=False)])
                elif family == 'mixed':
                    anchor = int(rng.choice(coupled_pool))
                    partners = [int(j) for j in coupled_pool if int(j) != anchor and nmi[anchor, j] >= 0.20]
                    if not partners:
                        continue
                    p1 = int(rng.choice(partners))
                    rem_c = [int(j) for j in coupled_pool if int(j) not in (anchor, p1)]
                    c_extra = rng.choice(rem_c, size=2, replace=False)
                    c4 = np.array([anchor, p1, *c_extra], dtype=np.int64)
                    clean_i = [int(j) for j in indep_pool if int(j) not in set(c4.tolist()) and nmi[j, c4].max() < 0.12]
                    if len(clean_i) < 2:
                        continue
                    i2 = rng.choice(clean_i, size=2, replace=False)
                    query = np.concatenate([c4, i2])
                else:
                    query = rng.choice(all_objs, size=q, replace=False)

                if len(np.unique(query)) != q:
                    continue
                rng.shuffle(query)
                if family == 'mixed':
                    sub_nmi = nmi[np.ix_(query, query)]
                    vals = sub_nmi[np.triu_indices(q, 1)]
                    if not ((vals >= 0.20).any() and (vals < 0.12).any()):
                        continue

                episodes.append(dict(
                    episode_id=len(episodes),
                    household=data['household'],
                    split=split_name,
                    day=int(day),
                    step=int(t),
                    family=family,
                    query=query.astype(np.int64),
                ))
                built += 1

    expected = n_days * 3 * per_day_per_family
    if len(episodes) != expected:
        raise RuntimeError(f'Expected {expected} episodes, built {len(episodes)}')
    return episodes


def sample_training_refs(data, batch_size, rng, *, q=6, min_step=12):
    """Sample unbiased (day, step) timeline positions and Q=6 dynamic-object subsets from train split."""
    slot = data['splits']['train']['slot']
    n_days, n_steps, m = slot.shape
    nmi = data['nmi']
    coupled_pool = data['coupled_pool']
    all_objs = np.arange(m, dtype=np.int64)
    refs = []
    while len(refs) < batch_size:
        d = int(rng.integers(n_days))
        t = int(rng.integers(min_step, n_steps))
        # Query subset depends strictly on static train-level pools, independent of (d, t).
        if float(rng.random()) < 0.45 and len(coupled_pool) >= 4:
            anchor = int(rng.choice(coupled_pool))
            ranked = sorted([int(j) for j in coupled_pool if int(j) != anchor], key=lambda j: -nmi[anchor, j])
            take_c = min(3, len(ranked))
            chosen_c = [anchor, *rng.choice(ranked[:min(len(ranked), 10)], size=take_c, replace=False).tolist()]
            rem = [int(j) for j in all_objs if int(j) not in chosen_c]
            query = np.array(chosen_c + rng.choice(rem, size=q - len(chosen_c), replace=False).tolist(), dtype=np.int64)
        else:
            query = rng.choice(all_objs, size=q, replace=False)
        if (slot[d, t, query] < 0).any():
            continue
        rng.shuffle(query)
        refs.append((d, t, query))
    return refs


def make_homer_batch(data, split_name, refs, *, window=48, dock_gap=0, clock_blind=False, device='cpu'):
    """Pack causal patrol windows, object/receptacle features, support masks, and time-of-day into a batch."""
    split = data['splits'][split_name]
    hist = split['history']
    slot = split['slot']
    k_max = data['k_max']
    b = len(refs)
    q = len(refs[0][2])

    events = np.zeros((b, q, k_max, window, 2), dtype=np.float32)
    valid_steps = np.zeros((b, window), dtype=bool)
    queries = np.zeros((b, q), dtype=np.int64)
    supports = np.zeros((b, q, k_max), dtype=np.int64)
    valid_alt = np.zeros((b, q, k_max), dtype=bool)
    tod = np.zeros((b, 4), dtype=np.float32)
    targets = np.zeros((b, q), dtype=np.int64)

    for r_i, (d, t, query) in enumerate(refs):
        start = max(0, t + 1 - window)
        span = t + 1 - start
        past = hist[d, start:t + 1][:, query].transpose(1, 2, 0, 3).copy()
        if dock_gap > 0:
            obs_len = max(0, span - int(dock_gap))
            past[:, :, obs_len:, :] = 0.0
        events[r_i, :, :, :span, :] = past
        valid_steps[r_i, :span] = True
        queries[r_i] = query
        supports[r_i] = data['support'][query]
        valid_alt[r_i] = data['valid_alt'][query]
        if not clock_blind:
            tau = float(t) / 108.0
            tod[r_i] = (
                np.sin(2.0 * np.pi * tau), np.cos(2.0 * np.pi * tau),
                np.sin(4.0 * np.pi * tau), np.cos(4.0 * np.pi * tau),
            )
        targets[r_i] = slot[d, t, query]

    dev = torch.device(device)
    return dict(
        obj_emb=torch.from_numpy(data['obj_emb']).to(dev),
        rec_emb=torch.from_numpy(data['rec_emb']).to(dev),
        events=torch.from_numpy(events).to(dev),
        valid_steps=torch.from_numpy(valid_steps).to(dev),
        query=torch.from_numpy(queries).to(dev),
        support=torch.from_numpy(supports).to(dev),
        valid_alt=torch.from_numpy(valid_alt).to(dev),
        tod=torch.from_numpy(tod).to(dev),
        targets=torch.from_numpy(targets).to(dev),
    )


def _center_relations_masked(scores, valid_alt):
    """Double-center [B, Q, Q, K, K] pairwise potentials strictly over valid slots (a < K_i, c < K_j)."""
    q = scores.shape[1]
    off_diag = ~torch.eye(q, dtype=torch.bool, device=scores.device)[None, :, :, None, None]
    pair_valid = valid_alt[:, :, None, :, None] & valid_alt[:, None, :, None, :] & off_diag
    scores = scores * pair_valid
    cnt_c = pair_valid.sum(dim=-1, keepdim=True).clamp_min(1)
    scores = (scores - scores.sum(dim=-1, keepdim=True) / cnt_c) * pair_valid
    cnt_a = pair_valid.sum(dim=-2, keepdim=True).clamp_min(1)
    scores = (scores - scores.sum(dim=-2, keepdim=True) / cnt_a) * pair_valid
    return scores


class HomerEpisodicEncoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.obs_proj = nn.Sequential(nn.Linear(5, width), nn.SiLU(), nn.Linear(width, width))
        self.obs_gru = nn.GRU(width, width, batch_first=True)
        self.alt_mix = nn.Linear(width, width)

    def forward(self, events, valid_steps, valid_alt):
        b, q, k, _, _ = events.shape
        mask_f = valid_alt.to(events.dtype)
        events = events * mask_f[..., None, None]
        insp, seen = events.unbind(-1)
        channels = torch.stack((
            insp,
            seen,
            insp * (1.0 - seen),
            insp.sum(2, keepdim=True) - insp,
            seen.sum(2, keepdim=True) - seen,
        ), dim=-1)
        projected = self.obs_proj(channels).flatten(0, 2)
        states, _ = self.obs_gru(projected)
        last = (valid_steps.sum(1).long() - 1).clamp_min(0).repeat_interleave(q * k)
        h = states[torch.arange(b * q * k, device=events.device), last].reshape(b, q, k, -1)
        k_cnt = mask_f.sum(2, keepdim=True).clamp_min(1.0).unsqueeze(-1)
        h_mean = (h * mask_f.unsqueeze(-1)).sum(2, keepdim=True) / k_cnt
        return (h + 0.5 * self.alt_mix(h - h_mean)) * mask_f.unsqueeze(-1)


class HomerNodeBackbone(nn.Module):
    """Shared longitudinal semantic + spatial + time-of-day + episodic encoder for SRF and Vanilla."""

    def __init__(self, num_objects, num_receptacles, obj_dim, rec_dim, width):
        super().__init__()
        self.obj_id_emb = nn.Embedding(num_objects, 24)
        self.rec_id_emb = nn.Embedding(num_receptacles, 24)
        self.obj_proj = nn.Linear(obj_dim + 24, width)
        self.rec_proj = nn.Linear(rec_dim + 24, width)
        self.tod_proj = nn.Linear(4, width)
        self.pair_mlp = nn.Sequential(nn.Linear(3 * width, width), nn.SiLU(), nn.Linear(width, width))
        self.episodic = HomerEpisodicEncoder(width)
        self.fusion = nn.LayerNorm(width)

    def forward(self, batch):
        query = batch['query']
        support = batch['support']
        valid_alt = batch['valid_alt']
        mask_f = valid_alt.to(batch['events'].dtype).unsqueeze(-1)

        obj_all = self.obj_proj(torch.cat((batch['obj_emb'], self.obj_id_emb.weight), dim=-1))
        rec_all = self.rec_proj(torch.cat((batch['rec_emb'], self.rec_id_emb.weight), dim=-1))

        q_obj = obj_all[query][:, :, None, :].expand(-1, -1, support.shape[-1], -1)
        q_rec = rec_all[support]
        q_tod = self.tod_proj(batch['tod'])[:, None, None, :].expand_as(q_obj)

        inv = self.pair_mlp(torch.cat((q_obj, q_rec, q_tod), dim=-1)) * mask_f
        epi = self.episodic(batch['events'], batch['valid_steps'], valid_alt)
        return self.fusion(inv + epi) * mask_f


class HomerVanillaForecaster(ComplexRoutineForecaster):
    """Ungated Vanilla Flow / Vanilla AR baseline with matched longitudinal + episodic backbone."""

    def __init__(self, num_objects, num_receptacles, obj_dim, rec_dim, width=96, k=4):
        super().__init__(width, history=1, k=k, node_dim=16)
        del self.events, self.graph
        self.backbone = HomerNodeBackbone(num_objects, num_receptacles, obj_dim, rec_dim, width)
        self.unary = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

    def condition_from_batch(self, batch):
        valid_alt = batch['valid_alt']
        mask_f = valid_alt.to(batch['events'].dtype).unsqueeze(-1)
        h = self.backbone(batch)
        unary = self.unary(h).squeeze(-1).masked_fill(~valid_alt, -1e9)
        k_cnt = mask_f.sum(2, keepdim=True).clamp_min(1.0)
        h_centered = (h - (h * mask_f).sum(2, keepdim=True) / k_cnt) * mask_f
        keys = self.match(h_centered) * mask_f
        return unary, keys, unary.new_zeros(len(unary)), valid_alt

    def forward(self, condition, x, t, *, edge_gate=None):
        unary, keys, reset, valid_alt = condition
        logits = super().forward((unary, keys, reset), x, t, edge_gate=edge_gate)
        return logits.masked_fill(~valid_alt, -1e9)


def homer_vanilla_objective(model, condition, y, method):
    mask = model.k
    unary_logits = model(condition, torch.full_like(y, mask), condition[0].new_zeros(len(y)))
    return joint_loss_k(model, condition, y, method, mask) + F.cross_entropy(unary_logits.flatten(0, 1), y.flatten())


@torch.no_grad()
def sample_homer_vanilla(model, condition, samples, method, *, generator=None):
    return sample_k(model, condition, samples, method, generator=generator)


def _pair_homer_condition(condition, order):
    unary, keys, reset, relations, gate, valid_alt = condition
    rows = torch.arange(len(order), device=order.device)
    return (
        unary[rows[:, None], order],
        keys[rows[:, None], order],
        reset,
        relations[rows[:, None, None], order[:, :, None], order[:, None, :]],
        gate[rows[:, None, None], order[:, :, None], order[:, None, :]],
        valid_alt[rows[:, None], order],
    )


class HomerSelectiveForecaster(nn.Module):
    """Selective Routine Flow (SRF) adapted to variable-support longitudinal household graphs."""

    def __init__(self, num_objects, num_receptacles, obj_dim, rec_dim, width=96, k=4):
        super().__init__()
        self.k = int(k)
        self.backbone = HomerNodeBackbone(num_objects, num_receptacles, obj_dim, rec_dim, width)
        self.unary = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
        self.match = nn.Linear(width, width, bias=False)
        self.strength = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 1), nn.Softplus())

        frame_width = max(8, width // 4)
        self.frame = nn.Sequential(nn.Linear(4, frame_width), nn.SiLU(), nn.Linear(frame_width, frame_width))
        self.pair_score = nn.Sequential(
            nn.Linear(width + 2 * frame_width + 2, width),
            nn.SiLU(),
            nn.Linear(width, 1),
        )
        self.logit_hazard = nn.Parameter(torch.logit(torch.tensor(0.20)))
        self.hop2_temp = nn.Parameter(torch.tensor(0.5))
        self.hop2_gate = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 1), nn.Softplus())
        self.pre_gate_net = nn.Sequential(nn.Linear(7, 24), nn.SiLU(), nn.Linear(24, 1))
        self.edge_gate_net = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.constant_(self.pre_gate_net[-1].bias, 0.5)
        nn.init.constant_(self.edge_gate_net[-1].bias, 0.5)
        self.bp_damp = nn.Parameter(torch.tensor(0.0))

    def _relations_and_gate(self, keys, frame, inspected, valid_alt):
        b, q, _, _ = keys.shape
        device = keys.device
        off_diag = ~torch.eye(q, dtype=torch.bool, device=device)[None]
        pair_valid = valid_alt[:, :, None, :, None] & valid_alt[:, None, :, None, :] & off_diag[..., None, None]
        pair_cnt = pair_valid.sum(dim=(-1, -2)).clamp_min(1)

        overlap = torch.einsum('nit,njt->nij', inspected, inspected)
        has_ov = (overlap > 0).to(frame.dtype)
        multi = (overlap > 1).to(frame.dtype)
        hazard = self.logit_hazard.sigmoid().clamp(0.01, 0.95)
        n_eff = _blind_effective_overlap(inspected, hazard)
        denom = overlap.clamp_min(1)[..., None, None, None]

        sync = torch.einsum('niatd,njctd->nijacd', frame, frame) / denom
        sync_sq = torch.einsum('niatd,njctd->nijacd', frame.square(), frame.square()) / denom
        sync_std = (torch.sqrt((sync_sq - sync.square()).clamp_min(0.0) + 1e-6) - 1e-3) * multi[..., None, None, None]

        common = keys[:, :, None, :, None, :] * keys[:, None, :, None, :, :]
        log_count = n_eff.log1p()
        ov_feat = torch.stack((log_count, has_ov), dim=-1)[..., None, None, :].expand(*common.shape[:-1], 2)
        raw = _center_relations_masked(
            self.pair_score(torch.cat((common, sync, sync_std, ov_feat), dim=-1)).squeeze(-1),
            valid_alt,
        )

        unit = F.normalize(frame, dim=-1, eps=1e-6) * inspected[:, :, None, :, None] * valid_alt[..., None, None]
        c_t = torch.einsum('niatd,njctd->nijact', unit, unit)
        denom_pair = overlap.clamp_min(1)[..., None, None]
        c_mean = (c_t.sum(-1) / denom_pair) * pair_valid
        c_sq = (c_t.square().sum(-1) / denom_pair) * pair_valid
        c_abs = (c_mean.abs().sum(dim=(-2, -1)) / pair_cnt) * has_ov
        c_disp = (((torch.sqrt((c_sq - c_mean.square()).clamp_min(0.0) + 1e-6) - 1e-3) * pair_valid).sum((-2, -1))
                  / pair_cnt) * multi

        raw_mag = (raw.abs() * pair_valid).sum(dim=(-2, -1)) / pair_cnt
        raw_max = raw.abs().masked_fill(~pair_valid, 0.0).amax(dim=(-2, -1))

        g0_feats = torch.stack((raw_mag, raw_max, c_abs, c_disp, log_count, has_ov, multi), dim=-1)
        g0 = self.pre_gate_net(g0_feats).squeeze(-1).sigmoid()
        g0 = 0.5 * (g0 + g0.transpose(1, 2)) * off_diag

        scale = F.softplus(self.hop2_temp) + 0.25
        belief = g0[..., None, None] * (raw / scale).tanh() * pair_valid
        if q > 2:
            hop2 = _center_relations_masked(
                torch.einsum('nikam,nkjmc->nijac', belief, belief) / (q - 2),
                valid_alt,
            )
        else:
            hop2 = torch.zeros_like(raw)
        hop2_mag = (hop2.abs() * pair_valid).sum(dim=(-2, -1)) / pair_cnt
        hop2_w = self.hop2_gate(torch.stack((log_count, raw_mag * g0, hop2_mag, c_disp), dim=-1)).squeeze(-1)
        propagated = _center_relations_masked(
            g0[..., None, None] * raw + hop2_w[..., None, None] * hop2,
            valid_alt,
        )

        gate_feats = torch.stack((raw_mag, raw_max, hop2_mag, c_abs, c_disp, log_count, has_ov, g0), dim=-1)
        gate = self.edge_gate_net(gate_feats).squeeze(-1).sigmoid()
        gate = 0.5 * (gate + gate.transpose(1, 2)) * off_diag
        return propagated, gate

    def condition_from_batch(self, batch):
        valid_alt = batch['valid_alt']
        events = batch['events'] * batch['valid_steps'][:, None, None, :, None] * valid_alt[..., None, None]
        mask_f = valid_alt.to(events.dtype).unsqueeze(-1)

        h = self.backbone(batch)
        unary = self.unary(h).squeeze(-1).masked_fill(~valid_alt, -1e9)
        k_cnt = mask_f.sum(2, keepdim=True).clamp_min(1.0)
        h_centered = (h - (h * mask_f).sum(2, keepdim=True) / k_cnt) * mask_f
        keys = self.match(h_centered) * mask_f

        other_events = events.sum(2, keepdim=True) - events
        frame_raw = self.frame(torch.cat((events, other_events), dim=-1)) * mask_f.unsqueeze(-2)
        frame_mean = frame_raw.sum(2, keepdim=True) / k_cnt.unsqueeze(-2)
        frame = (frame_raw - frame_mean) * mask_f.unsqueeze(-2)

        inspected = events[..., 0].amax(2)
        relations, gate = self._relations_and_gate(keys, frame, inspected, valid_alt)
        zeros = unary.new_zeros(len(unary))
        return unary, keys, zeros, relations * gate[..., None, None], gate, valid_alt

    def _single_interaction(self, unary, keys, reset, alts, t, edge_gate):
        n, q, _, d = keys.shape
        row = torch.arange(n, device=alts.device)[:, None]
        obj = torch.arange(q, device=alts.device)[None, :]
        values = keys[row, obj, alts.clamp_max(self.k - 1)]
        evidence = (alts != self.k)[:, None, :] & ~torch.eye(q, dtype=torch.bool, device=alts.device)[None]
        interactions = torch.einsum('niad,njd->niaj', keys, values) / (d ** 0.5)
        interactions = interactions * edge_gate[:, :, None, :]
        change = (interactions * evidence[:, :, None]).sum(-1) / evidence.sum(-1, keepdim=True).clamp_min(1).sqrt()
        weight = self.strength(torch.stack((t, reset), dim=-1))[:, :, None]
        return unary + weight * change

    def forward(self, condition, x, t):
        unary, keys, reset, relations, edge_gate, valid_alt = condition
        k = self.k
        mask_pair = k * k
        alts = unpack_pairs_k(x, k)
        n, q = alts.shape

        single = self._single_interaction(unary, keys, reset, alts, t, edge_gate)

        index = alts.clamp_max(k - 1)[:, None, :, None, None].expand(n, q, q, k, 1)
        external = relations.gather(-1, index).squeeze(-1)
        members = torch.arange(q, device=x.device) // 2
        ext_mask = members[:, None] != members[None, :]
        visible = (alts != k)[:, None, :] & ext_mask[None]
        single = single + (external * visible[..., None]).sum(2)

        masked_ext = (alts == k)[:, None, :] & ext_mask[None]
        valid_f = valid_alt.to(unary.dtype)
        p_unif = valid_f / valid_f.sum(-1, keepdim=True).clamp_min(1.0)
        p_centered = (unary.softmax(-1) - p_unif) * valid_f
        soft_msg = torch.einsum('nijac,njc->nija', relations, p_centered)
        gate_norm = (edge_gate * masked_ext.to(edge_gate.dtype)).sum(2, keepdim=True).clamp_min(1.0)
        single = single + torch.sigmoid(self.bp_damp) * (soft_msg * masked_ext[..., None]).sum(2) / gate_norm
        single = single.masked_fill(~valid_alt, -1e9)

        first = torch.arange(0, q, 2, device=x.device)
        scores = single[:, ::2, :, None] + single[:, 1::2, None, :] + relations[:, first, first + 1]
        pair_valid_block = valid_alt[:, ::2, :, None] & valid_alt[:, 1::2, None, :]
        scores = scores.masked_fill(~pair_valid_block, -1e9)

        states = torch.arange(mask_pair, device=x.device)
        known = torch.zeros_like(scores.flatten(2)).masked_fill(x[..., None] != states, -1e9)
        return torch.where((x == mask_pair)[..., None], scores.flatten(2), known)


def homer_srf_objective(model, condition, y, method, *, gate_l1=0.02, pair_ce_weight=0.5):
    unary, _, _, gated_rel, gate, valid_alt = condition
    q = unary.shape[1]
    off = ~torch.eye(q, dtype=torch.bool, device=gate.device)
    k = model.k
    order = sample_order_k(condition)
    paired = _pair_homer_condition(condition, order)
    alts = y.gather(1, order)
    target = pack_pairs_k(alts, k)

    logits = model(paired, torch.full_like(target, k * k), unary.new_zeros(len(y)))
    table = logits.unflatten(-1, (k, k))
    table_unary = torch.stack((table.logsumexp(-1), table.logsumexp(-2)), dim=2).flatten(1, 2)

    # All-pairs composite log-likelihood against detached calibrated unaries isolates conditional MI.
    left, right = torch.triu_indices(q, q, offset=1, device=y.device)
    pair_valid = valid_alt[:, left, :, None] & valid_alt[:, right, None, :]
    pair_logits = (
        unary[:, left, :, None].detach()
        + unary[:, right, None, :].detach()
        + gated_rel[:, left, right]
    ).masked_fill(~pair_valid, -1e9)
    pair_targets = k * y[:, left] + y[:, right]
    all_pairs_ce = F.cross_entropy(pair_logits.flatten(0, 1).flatten(1), pair_targets.flatten())

    return (
        joint_loss_k(model, paired, target, method, k * k)
        + 0.5 * F.cross_entropy(unary.flatten(0, 1), y.flatten())
        + 0.5 * F.cross_entropy(table_unary.flatten(0, 1), alts.flatten())
        + pair_ce_weight * all_pairs_ce
        + gate_l1 * gate[:, off].mean()
    )


@torch.no_grad()
def sample_homer_srf(model, condition, samples, method, *, generator=None):
    k = model.k
    mask_pair = k * k
    n, q = condition[0].shape[:2]
    chunks = []
    for start in range(0, samples, 128):
        size = min(128, samples - start)
        expanded = tuple(v.repeat_interleave(size, dim=0) for v in condition)
        order = sample_order_k(expanded, generator)
        paired = _pair_homer_condition(expanded, order)
        blocks = draw_tokens_k(model, paired, method, q // 2, mask_pair, generator=generator)
        alts = unpack_pairs_k(blocks, k)
        restored = torch.empty_like(alts).scatter_(1, order, alts).reshape(n, size, q).cpu()
        chunks.append(restored)
    return torch.cat(chunks, dim=1).numpy()


class LongitudinalHMMFilter:
    """Per-object Markov chain learned on train55 + exact Bayesian patrol filtering."""

    def __init__(self, data, *, trans_smooth=1.0, tod_blend=0.08, dock_gap=0, clock_blind=False):
        slot = data['splits']['train']['slot']
        valid_alt = data['valid_alt']
        n_days, n_steps, m = slot.shape
        k = data['k_max']
        self.valid_alt = valid_alt
        self.k_counts = data['k_counts']
        self.tod_blend = float(tod_blend)
        self.dock_gap = int(dock_gap)
        self.clock_blind = bool(clock_blind)

        self.init_prob = np.zeros((m, k), dtype=np.float64)
        self.stat_prob = np.zeros((m, k), dtype=np.float64)
        self.tod_prob = np.zeros((n_steps, m, k), dtype=np.float64)
        self.trans = np.zeros((m, k, k), dtype=np.float64)

        for j in range(m):
            kj = int(self.k_counts[j])
            s0 = slot[:, 0, j]
            c0 = np.bincount(s0[s0 >= 0], minlength=kj).astype(np.float64) + 0.5
            self.init_prob[j, :kj] = c0 / c0.sum()

            all_s = slot[:, :, j].ravel()
            ca = np.bincount(all_s[all_s >= 0], minlength=kj).astype(np.float64) + 0.5
            self.stat_prob[j, :kj] = ca / ca.sum()

            for s in range(n_steps):
                lo, hi = max(0, s - 2), min(n_steps, s + 3)
                win = slot[:, lo:hi, j].ravel()
                ct = np.bincount(win[win >= 0], minlength=kj).astype(np.float64) + 0.5
                self.tod_prob[s, j, :kj] = ct / ct.sum()

            prev = slot[:, :-1, j].ravel()
            nxt = slot[:, 1:, j].ravel()
            ok = (prev >= 0) & (nxt >= 0)
            mat = np.full((kj, kj), trans_smooth / kj, dtype=np.float64)
            np.add.at(mat, (prev[ok], nxt[ok]), 1.0)
            mat /= mat.sum(axis=1, keepdims=True)
            self.trans[j, :kj, :kj] = mat

    def marginals(self, day_history, query, t, *, window=48):
        start = max(0, t + 1 - window)
        cutoff = t - self.dock_gap
        q = len(query)
        k = self.valid_alt.shape[1]
        post = np.zeros((q, k), dtype=np.float64)
        for jj, obj in enumerate(query):
            kj = int(self.k_counts[obj])
            if self.clock_blind:
                p = self.stat_prob[obj, :kj].copy()
            else:
                p = self.init_prob[obj, :kj].copy() if start == 0 else self.tod_prob[start, obj, :kj].copy()
            for s in range(start, t + 1):
                if s > start:
                    ref_p = self.stat_prob[obj, :kj] if self.clock_blind else self.tod_prob[s, obj, :kj]
                    p = (1.0 - self.tod_blend) * (p @ self.trans[obj, :kj, :kj]) + self.tod_blend * ref_p
                if s <= cutoff:
                    insp = day_history[s, obj, :kj, 0] > 0.5
                    seen = day_history[s, obj, :kj, 1] > 0.5
                    if seen.any():
                        p = seen.astype(np.float64)
                    elif insp.any():
                        p = p * (~insp)
                        tot = p.sum()
                        fallback = self.stat_prob[obj, :kj] if self.clock_blind else self.tod_prob[s, obj, :kj]
                        p = (p / tot) if tot > 1e-12 else fallback.copy()
            post[jj, :kj] = p / p.sum()
        return post

    def sample(self, day_history, query, t, *, samples=1024, window=48, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        probs = self.marginals(day_history, query, t, window=window)
        draws = np.empty((samples, len(query)), dtype=np.int64)
        for jj in range(len(query)):
            kj = int(self.k_counts[query[jj]])
            draws[:, jj] = rng.choice(kj, size=samples, p=probs[jj, :kj])
        return draws


class LongitudinalChowLiuForest:
    """Maximum-weight Chow-Liu spanning forest combining 55-day co-location MI + HMM patrol marginals."""

    def __init__(self, data, hmm_filter, *, alpha=0.5, mi_thresh=0.02, beta=1.0, tod_radius=9, clock_blind=False):
        self.slot = data['splits']['train']['slot']
        self.k_counts = data['k_counts']
        self.valid_alt = data['valid_alt']
        self.k_max = data['k_max']
        self.hmm = hmm_filter
        self.alpha = float(alpha)
        self.mi_thresh = float(mi_thresh)
        self.beta = float(beta)
        self.tod_radius = int(tod_radius)
        self.clock_blind = bool(clock_blind)

    def _pair_stats(self, obj_i, obj_j, t):
        n_steps = self.slot.shape[1]
        if self.clock_blind:
            lo, hi = 0, n_steps
        else:
            lo = max(0, t - self.tod_radius)
            hi = min(n_steps, t + self.tod_radius + 1)
        si = self.slot[:, lo:hi, obj_i].ravel()
        sj = self.slot[:, lo:hi, obj_j].ravel()
        ok = (si >= 0) & (sj >= 0)
        ki, kj = int(self.k_counts[obj_i]), int(self.k_counts[obj_j])
        k = self.k_max
        joint = np.zeros((ki, kj), dtype=np.float64)
        np.add.at(joint, (si[ok], sj[ok]), 1.0)
        p_ij = (joint + self.alpha) / (joint.sum() + self.alpha * ki * kj)
        p_i = p_ij.sum(axis=1, keepdims=True)
        p_j = p_ij.sum(axis=0, keepdims=True)
        ratio = (p_ij / (p_i * p_j).clip(min=1e-12)).clip(min=1e-12)
        mi = float(max(0.0, (p_ij * np.log(ratio)).sum()))

        psi = np.zeros((k, k), dtype=np.float64)
        psi[:ki, :kj] = np.power(ratio, self.beta)
        return mi, psi

    def sample(self, day_history, query, t, *, samples=1024, window=48, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        unary = self.hmm.marginals(day_history, query, t, window=window)
        valid_q = self.valid_alt[query]
        k_q = self.k_counts[query]
        q, k = unary.shape

        scores = np.full((q, q), -1.0, dtype=np.float64)
        psi_mat = np.zeros((q, q, k, k), dtype=np.float64)
        for a, b in combinations(range(q), 2):
            mi, psi = self._pair_stats(int(query[a]), int(query[b]), t)
            psi_mat[a, b] = psi
            psi_mat[b, a] = psi.T
            if mi > self.mi_thresh:
                scores[a, b] = scores[b, a] = mi - self.mi_thresh

        edges = _kruskal_forest(scores)
        adj = [[] for _ in range(q)]
        for u, v in edges:
            adj[u].append(v)
            adj[v].append(u)

        # Preserve exact evidence zeros on ruled-out receptacles while keeping padded slots strictly 0.
        u_safe = np.where(valid_q & (unary > 0.0), unary, 0.0)
        for v in range(q):
            if u_safe[v].sum() <= 0.0:
                u_safe[v] = valid_q[v].astype(np.float64) / valid_q[v].sum()

        visited = [False] * q
        draws = np.empty((samples, q), dtype=np.int64)

        for root in range(q):
            if visited[root]:
                continue
            order = [root]
            parent = {root: -1}
            children = {root: []}
            visited[root] = True
            head = 0
            while head < len(order):
                u = order[head]
                head += 1
                for v in adj[u]:
                    if not visited[v]:
                        visited[v] = True
                        parent[v] = u
                        children[u].append(v)
                        children[v] = []
                        order.append(v)

            node_prod = {}
            msg_to_parent = {}
            for v in reversed(order):
                prod = u_safe[v].copy()
                for w in children[v]:
                    prod *= msg_to_parent[w]
                s = prod.sum()
                node_prod[v] = (prod / s) if s > 0 else (u_safe[v] / u_safe[v].sum())
                p = parent[v]
                if p != -1:
                    m = psi_mat[p, v] @ node_prod[v]
                    m = np.where(valid_q[p], m, 0.0)
                    ms = m.sum()
                    msg_to_parent[v] = (m / ms) if ms > 0 else (valid_q[p] / valid_q[p].sum())

            kr = int(k_q[root])
            root_dist = node_prod[root][:kr] / node_prod[root][:kr].sum()
            draws[:, root] = rng.choice(kr, size=samples, p=root_dist)
            for v in order[1:]:
                p = parent[v]
                kv = int(k_q[v])
                cond_tables = psi_mat[p, v, :, :kv] * node_prod[v][:kv][None, :]
                row_sums = cond_tables.sum(axis=1, keepdims=True)
                fallback = (u_safe[v, :kv] / u_safe[v, :kv].sum())[None, :]
                cond_tables = np.where(row_sums > 0, cond_tables / np.clip(row_sums, 1e-12, None), fallback)
                probs = cond_tables[draws[:, p]]  # [samples, kv]
                cdf = np.cumsum(probs, axis=1)
                cdf[:, -1] = 1.0
                u_rand = rng.random((samples, 1))
                draws[:, v] = (u_rand > cdf).sum(axis=1)
        return draws


def exact_shortest_tour_meters(dist, hub_idx, target_receptacles):
    """Exact optimal physical walking distance (meters) from `hub_idx` visiting all distinct target receptacles."""
    uniq = sorted(set(int(u) for u in target_receptacles))
    if not uniq:
        return 0.0
    best = float('inf')
    for perm in permutations(uniq):
        d = dist[hub_idx, perm[0]]
        for i in range(len(perm) - 1):
            d += dist[perm[i], perm[i + 1]]
        if d < best:
            best = d
    return float(best)


def _cramers_v_variable(pairs, counts, n):
    """Bergsma (2013) bias-corrected Cramér's V over observed positive-margin categories."""
    q = counts.shape[0]
    v = np.zeros((q, q), dtype=np.float64)
    if n <= 1:
        return v
    pos_counts = (counts > 0).sum(axis=-1).astype(np.float64)
    denom_mat = counts[:, :, None, None] * counts[None, None, :, :]
    phi2 = (pairs.astype(np.float64) ** 2 / denom_mat.clip(min=1e-12)).sum(axis=(1, 3)) - 1.0

    for i in range(q):
        ri = pos_counts[i]
        if ri < 2:
            continue
        r_corr = ri - (ri - 1.0) ** 2 / (n - 1.0)
        for j in range(i + 1, q):
            cj = pos_counts[j]
            if cj < 2:
                continue
            c_corr = cj - (cj - 1.0) ** 2 / (n - 1.0)
            phi2_corr = max(0.0, phi2[i, j] - (ri - 1.0) * (cj - 1.0) / (n - 1.0))
            scale = min(r_corr - 1.0, c_corr - 1.0)
            if scale > 1e-9:
                val = float(np.clip(np.sqrt(phi2_corr / scale), 0.0, 1.0))
                v[i, j] = v[j, i] = val
    return v


def _slot_posterior(counts, allowed, p0, strength, kappa_0):
    prior = allowed * p0
    mass = prior.sum(-1, keepdims=True)
    prior = np.where(mass > 0, prior, allowed.astype(np.float64))
    prior /= np.where(mass > 0, mass, allowed.sum(-1, keepdims=True).clip(min=1))
    valid = counts * allowed
    n = valid.sum(axis=-1, keepdims=True)
    v = strength[..., None]
    conc = kappa_0 * (1.0 - v) / np.clip(v, 1e-4, None)
    total = n + conc
    joint = (valid + conc * prior) / np.where(total > 0, total, 1.0)
    return np.where((v > 1e-6) & (n > 0), joint, prior)


def _greedy_expected_remaining_cost(u_start, q_post, rem_unfound, rem_allowed, support_q, dist, inspect_cost):
    """Heuristic expected remaining travel + inspection cost along greedy rate-ordered candidate sites."""
    if not rem_unfound.any():
        return 0.0
    cand = sorted({
        int(support_q[j, a])
        for j in np.flatnonzero(rem_unfound)
        for a in range(support_q.shape[1]) if rem_allowed[j, a] and q_post[j, a] > 1e-9
    })
    if not cand:
        return 0.0

    # Order remaining candidate receptacles sequentially by expected rate from current cursor.
    cur = int(u_start)
    rem_sites = set(cand)
    cum_checked = np.zeros(len(rem_unfound), dtype=np.float64)
    total = 0.0
    while rem_sites:
        best_w = None
        best_score = -1.0
        for w in rem_sites:
            gain = 0.0
            for j in np.flatnonzero(rem_unfound):
                mask = rem_allowed[j] & (support_q[j] == w)
                if mask.any():
                    gain += float(q_post[j, mask].sum())
            rate = gain / (dist[cur, w] + inspect_cost)
            if rate > best_score:
                best_score = rate
                best_w = w
        if best_w is None:
            break
        rem_sites.remove(best_w)
        # Probability that at least one still-unfound object needs this visit (not all already found earlier).
        active_prob = 1.0 - float(np.prod([
            min(1.0, cum_checked[j]) if rem_unfound[j] else 1.0
            for j in range(len(rem_unfound))
        ]))
        if active_prob <= 1e-6:
            break
        total += active_prob * (dist[cur, best_w] + inspect_cost)
        cur = best_w
        for j in np.flatnonzero(rem_unfound):
            mask = rem_allowed[j] & (support_q[j] == best_w)
            if mask.any():
                cum_checked[j] = min(1.0, cum_checked[j] + float(q_post[j, mask].sum()))
    return total


def _spatial_lookahead_costs(cand_recs, pos, prob, counts, onehot_alive, draws_rec_alive,
                             support_q, allowed, found, p0, v, strength, dist, inspect_cost, kappa_0):
    """1-step lookahead partitioning joint surviving draws by exact multi-object hit bitmask at u."""
    out = np.empty(len(cand_recs), dtype=np.float64)
    unfound = ~found
    n_alive = len(draws_rec_alive)

    for idx_u, u in enumerate(cand_recs):
        step_c = dist[pos, u] + inspect_cost
        has_u = (support_q == u) & allowed & unfound[:, None]
        objs_u = np.flatnonzero(has_u.any(axis=1))
        if len(objs_u) == 0:
            out[idx_u] = step_c + 1e6
            continue

        next_strength = strength.copy()
        for j in objs_u:
            next_strength = np.maximum(next_strength, v[j])
        next_allowed = allowed & ~(support_q == u)

        if n_alive >= 8:
            hit_mat = (draws_rec_alive[:, objs_u] == u)
            weights_bit = (1 << np.arange(len(objs_u), dtype=np.int64))
            codes = hit_mat @ weights_bit
            uniq_codes, inv, code_cnts = np.unique(codes, return_inverse=True, return_counts=True)
            exp_rem = 0.0
            for c_idx, code in enumerate(uniq_codes):
                w_out = float(code_cnts[c_idx]) / float(n_alive)
                rem_unfound = unfound.copy()
                for b_pos, j in enumerate(objs_u):
                    if (code >> b_pos) & 1:
                        rem_unfound[j] = False
                if not rem_unfound.any():
                    continue
                sub_counts = onehot_alive[inv == c_idx].sum(0, dtype=np.float64)
                q_post = _slot_posterior(sub_counts, next_allowed, p0, next_strength, kappa_0)
                exp_rem += w_out * _greedy_expected_remaining_cost(
                    u, q_post, rem_unfound, next_allowed, support_q, dist, inspect_cost,
                )
            out[idx_u] = step_c + exp_rem
        else:
            # Fallback when particles are nearly exhausted: score marginal miss vs hit outcomes cleanly.
            p_hit_each = (prob * has_u).sum(axis=1)
            p_miss_all = float(np.prod(1.0 - p_hit_each[objs_u]))
            q_miss = _slot_posterior(np.zeros_like(counts), next_allowed, p0, next_strength, kappa_0)
            rem_miss = _greedy_expected_remaining_cost(
                u, q_miss, unfound, next_allowed, support_q, dist, inspect_cost,
            )
            rem_hit = 0.0
            if 1.0 - p_miss_all > 1e-8:
                rem_unfound = unfound.copy()
                rem_unfound[objs_u[np.argmax(p_hit_each[objs_u])]] = False
                rem_hit = _greedy_expected_remaining_cost(
                    u, q_miss, rem_unfound, next_allowed, support_q, dist, inspect_cost,
                )
            out[idx_u] = step_c + p_miss_all * rem_miss + (1.0 - p_miss_all) * rem_hit
    return out


def run_furniture_search_episode(draws_slot, truth_slot, support_q, valid_alt_q, dist, hub_idx, rng, *,
                                 truth_rec=None, num_receptacles=None, policy='rate_greedy',
                                 inspect_cost=1.0, kappa_0=12.0, object_names=None,
                                 rec_labels=None, return_trace=False):
    """Closed-loop multi-object physical search over shared household receptacles."""
    draws_slot = np.asarray(draws_slot, dtype=np.int64)
    truth_slot = np.asarray(truth_slot, dtype=np.int64)
    support_q = np.asarray(support_q, dtype=np.int64)
    valid_alt_q = np.asarray(valid_alt_q, dtype=bool)
    n, q = draws_slot.shape
    k = support_q.shape[1]

    if policy not in ('rate_greedy', 'lookahead'):
        raise ValueError(f'Unknown furniture search policy: {policy}')
    if ((draws_slot < 0).any() or (draws_slot >= k).any()
            or not np.all(valid_alt_q[np.arange(q)[None, :], draws_slot])):
        raise ValueError('Sampled slots fall outside valid per-object candidate supports')

    if truth_rec is None:
        if ((truth_slot < 0).any() or (truth_slot >= k).any()
                or not np.all(valid_alt_q[np.arange(q), truth_slot])):
            raise ValueError('Out-of-support truth_slot requires explicit physical truth_rec')
        truth_rec = support_q[np.arange(q), truth_slot]
    else:
        truth_rec = np.asarray(truth_rec, dtype=np.int64)
        if (truth_rec < 0).any():
            raise ValueError('Physical truth_rec must be non-negative')

    n_rec = int(support_q.max() + 1) if num_receptacles is None else int(num_receptacles)
    draws_rec = support_q[np.arange(q)[None, :], draws_slot]

    onehot = np.eye(k, dtype=np.float32)[draws_slot]
    counts = onehot.sum(0, dtype=np.float64)
    k_each = valid_alt_q.sum(-1, keepdims=True).clip(min=1)
    p0 = (counts + valid_alt_q / k_each) / (n + 1.0)
    pairs = _pair_counts(onehot)
    v = _cramers_v_variable(pairs, counts, n)

    alive = np.ones(n, dtype=bool)
    visited_rec = set()
    checked = ~valid_alt_q.copy()
    found = np.zeros(q, dtype=bool)
    pos = int(hub_idx)
    travel_meters = 0.0
    visits = 0
    trace = []
    first_shift = 0.0
    before_first = None
    first_touched = None

    while True:
        allowed = ~checked
        constrained = (checked & valid_alt_q).any(-1)
        strength = np.max(v, axis=1, where=constrained[None, :], initial=0.0)
        prob = _slot_posterior(counts, allowed, p0, strength, kappa_0)

        if visits == 1 and before_first is not None:
            untouched = ~(first_touched | found)
            if untouched.any():
                shift = 0.5 * np.abs(prob[untouched] - before_first[untouched]).sum(-1)
                first_shift = float(shift.mean())
        if found.all():
            break

        cand_recs = sorted({
            int(support_q[j, a])
            for j in range(q) if not found[j]
            for a in range(k) if allowed[j, a] and int(support_q[j, a]) not in visited_rec
        })

        if cand_recs:
            gains = np.array([
                sum(float(prob[j, a]) for j in range(q) if not found[j]
                    for a in range(k) if allowed[j, a] and support_q[j, a] == u)
                for u in cand_recs
            ], dtype=np.float64)
            rates = gains / (np.array([dist[pos, u] for u in cand_recs], dtype=np.float64) + inspect_cost)

            if policy == 'lookahead' and len(cand_recs) > 1:
                costs = _spatial_lookahead_costs(
                    cand_recs, pos, prob, counts, onehot[alive], draws_rec[alive],
                    support_q, allowed, found, p0, v, strength, dist, inspect_cost, kappa_0,
                )
                keep = np.flatnonzero(costs <= costs.min() + 1e-9)
            else:
                keep = np.arange(len(cand_recs))

            best_rate = rates[keep].max()
            tied = keep[rates[keep] >= best_rate - 1e-12]
            pick = int(tied[0] if len(tied) == 1 else tied[rng.integers(len(tied))])
            u = cand_recs[pick]
            exp_gain_u = float(gains[pick])
        else:
            # Exhaustive nearest-unvisited sweep if a rare held-out object sits outside its training support.
            rem_house = [w for w in range(n_rec) if w not in visited_rec]
            if not rem_house:
                raise RuntimeError('Visited every household receptacle without locating target object')
            u = min(rem_house, key=lambda w: (dist[pos, w], w))
            exp_gain_u = 0.0

        if visits == 0:
            before_first = prob.copy()
            first_touched = (support_q == u).any(axis=1) & valid_alt_q.any(axis=1)

        step_m = float(dist[pos, u])
        travel_meters += step_m
        prev_pos = pos
        pos = u
        visited_rec.add(u)
        visits += 1

        found_here = []
        ruled_out_here = []
        for j in range(q):
            has_slot = valid_alt_q[j] & (support_q[j] == u)
            if has_slot.any():
                checked[j, has_slot] = True
            hit = bool(truth_rec[j] == u)
            if hit and not found[j]:
                found[j] = True
                found_here.append(j)
            elif has_slot.any() and not hit and not found[j]:
                ruled_out_here.append(j)
            if has_slot.any() or hit:
                alive &= (draws_rec[:, j] == u) == hit

        counts = onehot[alive].sum(0, dtype=np.float64)

        if return_trace:
            next_allowed = ~checked
            next_constrained = (checked & valid_alt_q).any(-1)
            next_strength = np.max(v, axis=1, where=next_constrained[None, :], initial=0.0)
            after_prob = _slot_posterior(counts, next_allowed, p0, next_strength, kappa_0)
            obj_beliefs = {}
            for j in range(q):
                label_j = object_names[j] if object_names is not None else f'obj_{j}'
                if found[j]:
                    rec_u = int(truth_rec[j])
                    rname = rec_labels[rec_u] if rec_labels is not None else str(rec_u)
                    obj_beliefs[label_j] = {'FOUND_AT': rname}
                else:
                    obj_beliefs[label_j] = {
                        (rec_labels[int(support_q[j, a])] if rec_labels is not None else str(int(support_q[j, a]))):
                        round(float(after_prob[j, a]), 4)
                        for a in range(k) if valid_alt_q[j, a]
                    }
            trace.append(dict(
                visit=visits,
                from_receptacle=rec_labels[prev_pos] if rec_labels is not None else str(prev_pos),
                to_receptacle=rec_labels[u] if rec_labels is not None else str(u),
                step_meters=round(step_m, 3),
                cum_meters=round(travel_meters, 3),
                expected_hits_at_u=round(exp_gain_u, 4),
                found_objects=[object_names[j] if object_names is not None else j for j in found_here],
                ruled_out_objects=[object_names[j] if object_names is not None else j for j in ruled_out_here],
                surviving_particles=int(alive.sum()),
                posterior_after=obj_beliefs,
            ))

    out = dict(
        travel_meters=float(travel_meters),
        total_effort=float(travel_meters + inspect_cost * visits),
        visits=float(visits),
        post_visit1_untouched_l1_shift=first_shift,
        **{f'found_at_{b}m': float(travel_meters <= b + 1e-9) for b in TRAVEL_BUDGETS},
    )
    if return_trace:
        out['trace'] = trace
    return out
