"""Stage 1 HOMER+ native sensing, exposure-aware forecasting and classical baselines."""
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from zipfile import BadZipFile

import numpy as np
import torch
import torch.nn.functional as F

from .homer_closed_loop import (
    ROOMS, HomerSelectiveForecaster, HomerVanillaForecaster, LongitudinalChowLiuForest,
    LongitudinalHMMFilter, _center_relations_masked, _compute_nmi_matrix,
)

DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "runs" / "stage1_native_cache"
_PARSER_VERSION = 1
EXPOSED, CLOSED, UNKNOWN_DOOR = range(3)
UNKNOWN_PLACEMENT, INSIDE, ON, ROOM = range(4)


@dataclass(frozen=True)
class NativeLayout:
    """Public canonical node order. Indices into day arrays are dense within each axis."""
    node_ids: tuple
    classes: tuple
    categories: tuple
    rec_indices: tuple
    obj_indices: tuple
    grid: tuple

    @classmethod
    def from_common(cls, common):
        ids = tuple(common["node_ids"])
        static = set(common["static_nodes"])
        grid = tuple(range(common["start_time"], common["end_time"] + 1, common["dt"]))
        return cls(ids, tuple(common["node_classes"]), tuple(common["node_categories"]),
                   tuple(i for i, n in enumerate(ids) if n in static and n != -1),
                   tuple(i for i, n in enumerate(ids) if n not in static and n != -1), grid)

    @property
    def rec_ids(self):
        return tuple(self.node_ids[i] for i in self.rec_indices)


def door_state(node):
    if node is None or node.get("properties") is None:
        return UNKNOWN_DOOR
    if "CAN_OPEN" not in node["properties"]:
        return EXPOSED
    if node.get("states") is None:
        return UNKNOWN_DOOR
    return CLOSED if "CLOSED" in node["states"] else EXPOSED


def _digest(*parts):
    return sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()[:32]


def _source(path):
    st = path.stat()
    return str(path.resolve()), st.st_size, st.st_mtime_ns


def _cached_arrays(path, build):
    if path is None:
        return build()
    try:
        with np.load(path, allow_pickle=False) as archive:
            return {key: archive[key] for key in archive.files}
    except (FileNotFoundError, BadZipFile, EOFError, ValueError):
        pass
    result = build()
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            np.savez_compressed(f, **result)
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)
    return result


def _grid_frames(times, grid):
    # The published preprocessor compares float32 times. Keep its exact tie semantics.
    times = np.asarray(times, dtype=np.float32)
    grid = np.asarray(grid, dtype=np.float32)
    if not len(times) or not np.isfinite(times).all() or (np.diff(times) < 0).any():
        raise ValueError("Raw frame timestamps must be finite and nondecreasing")
    frame = np.searchsorted(times, grid, side="right") - 1
    if (frame < 0).any():
        raise ValueError("Official grid starts before the first native graph")
    return frame.astype(np.int32)


def _native_day(raw_json, processed_pt, layout):
    raw = json.loads(raw_json.read_bytes())
    pt = torch.load(processed_pt, map_location="cpu", weights_only=False)
    grid = np.asarray(pt["times"], dtype=np.float32)
    if tuple(pt["node_ids"]) != layout.node_ids or not np.array_equal(grid, layout.grid):
        raise ValueError(f"Canonical nodes or time grid mismatch in {processed_pt}")
    frames = _grid_frames(raw["times"], grid)
    if len(raw["graphs"]) != len(raw["times"]):
        raise ValueError(f"Native graph/time length mismatch in {raw_json}")
    edges = np.asarray(pt["edges"])
    if edges.shape != (len(grid), len(layout.node_ids), len(layout.node_ids)):
        raise ValueError(f"Unexpected processed edge shape in {processed_pt}")
    if not np.all(np.count_nonzero(edges, axis=-1) == 1):
        raise ValueError(f"Processed parent is not unique in {processed_pt}")
    parent = edges.argmax(-1)
    rec_pos = {idx: r for r, idx in enumerate(layout.rec_indices)}
    ids = layout.node_ids
    r_by_id = {ids[idx]: r for idx, r in rec_pos.items()}
    obj_ids = {ids[i] for i in layout.obj_indices}
    t, m, r = len(grid), len(layout.obj_indices), len(layout.rec_indices)
    door = np.full((t, r), UNKNOWN_DOOR, dtype=np.uint8)
    can_open = np.zeros(r, dtype=bool)
    rec = np.full((t, m), -1, dtype=np.int16)
    rel = np.zeros((t, m), dtype=np.uint8)
    direct_counts = np.zeros((r, 2), dtype=np.int32)
    close = np.zeros((r, r), dtype=bool)
    # Public geometry only. The loader uses exclusively day 000 of the training split.
    room = np.empty(r, dtype=np.int16)
    for idx, ri in rec_pos.items():
        ancestor = idx
        for _ in ids:
            if layout.categories[ancestor] == "Rooms":
                break
            ancestor = parent[0, ancestor]
        else:
            raise ValueError(f"No public room ancestor for {ids[idx]} in {processed_pt}")
        room[ri] = ROOMS.index(layout.classes[ancestor])

    for ti, frame in enumerate(frames):
        graph = raw["graphs"][frame]
        for node in graph["nodes"]:
            ri = r_by_id.get(node["id"])
            if ri is not None:
                door[ti, ri] = door_state(node)
                can_open[ri] |= "CAN_OPEN" in (node.get("properties") or [])
        typed = {}
        for edge in graph["edges"]:
            a, b, kind = edge["from_id"], edge["to_id"], edge["relation_type"]
            ri = r_by_id.get(b)
            if ri is None:
                continue
            if kind == "CLOSE" and a in r_by_id and a != b:
                close[ri, r_by_id[a]] = close[r_by_id[a], ri] = True
            elif kind in ("INSIDE", "ON"):
                code = INSIDE if kind == "INSIDE" else ON
                old = typed.setdefault((a, b), code)
                if old != code:
                    typed[a, b] = UNKNOWN_PLACEMENT
                if a in obj_ids and door[ti, ri] == CLOSED:
                    direct_counts[ri, code - 1] += 1
        for j, idx in enumerate(layout.obj_indices):
            child = idx
            for _ in ids:
                target = parent[ti, child]
                if target in rec_pos:
                    rec[ti, j] = rec_pos[target]
                    rel[ti, j] = (ROOM if layout.categories[target] == "Rooms" else
                                  typed.get((ids[child], ids[target]), UNKNOWN_PLACEMENT))
                    break
                if target == child or ids[target] == -1:
                    break
                child = target
    return dict(raw_frame=frames, times=grid, door=door, can_open=can_open, parent_rec=rec,
                placement=rel, closed_direct_counts=direct_counts, room=room, close=close)


def _day_key(raw_json, processed_pt, layout):
    return _digest(_PARSER_VERSION, _source(raw_json), _source(processed_pt), vars(layout))


def read_native_day(raw_json, processed_pt, layout, *, cache_dir=None):
    """Align latest raw graph at or before each published time, including the last equal-time frame.

    parent_rec indexes layout.rec_ids; room floor placements use ROOM, not INSIDE.
    closed_direct_counts [R,2] is a raw aligned-edge audit ordered (INSIDE, ON).
    """
    raw_json, processed_pt = Path(raw_json), Path(processed_pt)
    key = _day_key(raw_json, processed_pt, layout)
    path = Path(cache_dir) / f"day-{key}.npz" if cache_dir is not None else None
    return _cached_arrays(path, lambda: _native_day(raw_json, processed_pt, layout))


def fit_exterior_prior(train, layout):
    """MLE of P(ON | j at u) on train chronological snapshots with a typed placement.

    Empty object/site cells back off to site, then closable class, then all closables.
    Observed zero and one are retained. Unknown relations and room edges never vote.
    """
    rec = train["parent_rec"]
    relation = train["placement"]
    m, r = rec.shape[-1], len(layout.rec_indices)
    j = np.broadcast_to(np.arange(m), rec.shape)
    keys = j * r + rec
    known = (rec >= 0) & ((relation == INSIDE) | (relation == ON))
    n = np.bincount(keys[known], minlength=m*r).reshape(m,r)
    on = np.bincount(keys[known & (relation == ON)], minlength=m*r).reshape(m,r)
    pool_n, pool_on = n.sum(axis=0), on.sum(axis=0)
    closable = np.asarray(train["can_open"]).reshape(-1, r).any(axis=0)
    all_closed = pool_on[closable].sum() / max(1, pool_n[closable].sum())
    cls = np.array([layout.classes[i] for i in layout.rec_indices])
    prior = np.empty_like(on, dtype=np.float32)
    for ri in range(r):
        same = (cls == cls[ri]) & closable
        fallback = pool_on[same].sum() / pool_n[same].sum() if pool_n[same].sum() else all_closed
        if pool_n[ri]:
            fallback = pool_on[ri] / pool_n[ri]
        prior[:, ri] = fallback
    return np.divide(on, n, out=prior, where=n > 0)


def make_patrol_events(world, visits, p_ext, *, support, valid_alt, sensor="native_closed",
                       rng_key=0, open_exposure=1.0, p_det=1.0):
    """Generate [D,T,M,K,(alpha,seen)] on fixed visit traces, using hidden placement only for hits.

    Alpha excludes the detector success p_det. Missing native doors are censored.
    Unknown placement on a closed site uses a single latent exterior draw per
    contiguous stay, shared across repeat patrols, rather than rerolling on visits.
    """
    if sensor not in ("native_closed", "transparent"):
        raise ValueError("Unknown patrol sensor")
    if not 0 <= open_exposure <= 1 or not 0 <= p_det <= 1:
        raise ValueError("Exposure and detection probabilities must be in [0,1]")
    visits = np.asarray(visits, dtype=bool)
    door, rec, rel = world["door"], world["parent_rec"], world["placement"]
    d, t, m = rec.shape
    if visits.shape != door.shape or door.shape[:2] != (d, t) or rel.shape != rec.shape:
        raise ValueError("Mismatched visit, door, or placement axes")
    if p_ext.shape != (m, door.shape[-1]) or support.shape != valid_alt.shape or support.shape[0] != m:
        raise ValueError("Mismatched prior or candidate support axes")
    if not np.isfinite(p_ext).all() or (p_ext < 0).any() or (p_ext > 1).any():
        raise ValueError("Invalid train exterior probability")
    inspected = visits[:, :, support] & valid_alt
    truth = rec[..., None] == support
    if sensor == "transparent":
        alpha = inspected.astype(np.float32) * open_exposure
        visible = inspected & truth
    else:
        prior = p_ext[np.arange(m)[:, None], support]
        site_door = door[:, :, support]
        alpha = np.where(site_door == CLOSED, prior, site_door == EXPOSED) * open_exposure * inspected
        rng = np.random.default_rng(rng_key)
        ext_rng = rng.random((d, t, m))
        for ti in range(1, t):
            persist = rec[:, ti] == rec[:, ti-1]
            ext_rng[:, ti] = np.where(persist, ext_rng[:, ti-1], ext_rng[:, ti])
        ext = (rel[..., None] == ON) | ((rel[..., None] == UNKNOWN_PLACEMENT) & (ext_rng[..., None] < prior))
        visible = inspected & truth & ((site_door == EXPOSED) | ((site_door == CLOSED) & ext))
    detect = open_exposure * p_det
    if detect < 1:
        rng = np.random.default_rng(np.random.SeedSequence(rng_key).spawn(1)[0])
        visible &= rng.random((d, t, m, 1)) < detect
    return np.stack((alpha, visible), axis=-1).astype(np.float32)


def _public_floorplan(layout, train_map):
    """Construct the legacy metric on all canonical static sites, using training day 000 only."""
    room = train_map["room"]
    close = train_map["close"] & (room[:, None] == room[None, :])
    r = len(room)
    hub = r + len(ROOMS)
    dist = np.full((hub + 1, hub + 1), np.inf)
    np.fill_diagonal(dist, 0)
    dist[r:hub, hub] = dist[hub, r:hub] = 3.5
    is_floor = np.array([layout.categories[i] == "Rooms" for i in layout.rec_indices])
    dist[np.arange(r), r+room] = dist[r+room, np.arange(r)] = np.where(is_floor, 0., 1.75)
    a, b = np.nonzero(close)
    dist[a, b] = 1.5
    for via in range(hub + 1):
        dist = np.minimum(dist, dist[:, [via]] + dist[[via], :])
    rooms = [ROOMS[i] for i in room]
    labels = [f"{layout.classes[idx]}@{rm}#{layout.node_ids[idx]}"
              for idx, rm in zip(layout.rec_indices, rooms)]
    return dict(dist=dist, hub_idx=hub, num_receptacles=r, rec_rooms=rooms,
                rec_labels=labels + [f"center@{rm}" for rm in ROOMS] + ["hallway_hub"],
                close_deg=close.sum(axis=1).astype(np.float32))


def _features(processed, obj_indices, layout, floorplan):
    embedding = torch.load(processed / "common_embedding_map.pt", map_location="cpu",
                           weights_only=False)["objects"]

    def normalized(indices):
        vectors = np.stack([np.asarray(embedding[idx], dtype=np.float32) for idx in indices])
        return vectors / np.maximum(1e-6, np.linalg.norm(vectors, axis=-1, keepdims=True))

    r = len(layout.rec_indices)
    room = np.array([ROOMS.index(rm) for rm in floorplan["rec_rooms"]])
    floor = np.array([layout.categories[idx] == "Rooms" for idx in layout.rec_indices])
    dist = floorplan["dist"]
    spatial = np.column_stack((dist[:r, floorplan["hub_idx"]] / 10, floorplan["close_deg"] / 5,
                               dist[:r, :r].mean(axis=1) / 10, floor))
    rec_emb = np.column_stack((normalized(layout.rec_indices), np.eye(len(ROOMS))[room], spatial))
    return normalized(obj_indices), rec_emb.astype(np.float32)


def _patrol_visits(days, steps, sites, nvisits, seed):
    if nvisits < 0:
        raise ValueError("patrol_per_step must be nonnegative")
    visits = np.zeros((days, steps, sites), dtype=bool)
    for d in range(days):
        rng = np.random.default_rng([*seed, d, 701])
        for t in range(steps):
            visits[d, t, rng.choice(sites, min(sites, nvisits), replace=False)] = True
    return visits


def _day_inputs(hdir, part):
    raw = {int(path.stem): path for path in (hdir / f"routines_{part}").glob("*.json")}
    pts = {int(path.stem): path for path in (hdir / "processed_seqLM_coarse" / part).glob("*.pt")}
    if not raw or set(raw) != set(pts):
        raise ValueError(f"Native and processed day IDs differ or are missing in {hdir}/{part}")
    return [(raw[i], pts[i]) for i in sorted(raw)]


def _stack_days(days):
    keys = ("parent_rec", "placement", "door", "can_open")
    return {key: np.stack([day[key] for day in days]) for key in keys}


def load_stage1_household(root, household, *, cache_dir=DEFAULT_CACHE_DIR, sensor="native_closed",
                          patrol_seed=2026, train_days=55, k_max=4, patrol_per_step=3,
                          open_exposure=1.0, p_det=1.0):
    """Load legacy-compatible inputs using compact aligned native records and cached patrols.

    Public receptacles come from the supplied canonical static inventory. A physical
    held-out truth outside its training top-K remains in rec, with slot=-1.
    """
    if sensor not in ("native_closed", "transparent") or k_max < 2:
        raise ValueError("Expected a Stage 1 sensor and k_max >= 2")
    hdir = Path(root) / household
    processed = hdir / "processed_seqLM_coarse"
    common_file = processed / "common_data.json"
    layout = NativeLayout.from_common(json.loads(common_file.read_bytes()))
    development = _day_inputs(hdir, "train")
    if not 0 < train_days < len(development):
        raise ValueError("At least one distinct train and validation day is required")
    inputs = dict(train=development[:train_days], val=development[train_days:], test=_day_inputs(hdir, "test"))
    day_keys = {name: [_day_key(raw, pt, layout) for raw, pt in pairs] for name, pairs in inputs.items()}
    cache = Path(cache_dir) if cache_dir is not None else None

    def load_days(name):
        return [read_native_day(raw, pt, layout, cache_dir=cache) for raw, pt in inputs[name]]

    train_native = load_days("train")
    floorplan = _public_floorplan(layout, train_native[0])
    train = _stack_days(train_native)
    train_rec = train["parent_rec"]
    r = len(layout.rec_indices)
    picked = []
    rows = []
    for j in range(train_rec.shape[-1]):
        locations, counts = np.unique(train_rec[..., j], return_counts=True)
        known = locations >= 0
        if known.sum() >= 2:
            if not known.all():
                raise ValueError(f"Missing train physical location of mobile object {j}")
            picked.append(j)
            rows.append(locations[np.argsort(-counts, kind="stable")[:k_max]])
    if not picked:
        raise ValueError(f"No mobile training objects in {household}")
    m = len(picked)
    support = np.empty((m, k_max), dtype=np.int64)
    k_counts = np.array([len(row) for row in rows])
    valid_alt = np.arange(k_max) < k_counts[:, None]
    for j, row in enumerate(rows):
        support[j].fill(row[0])
        support[j, :len(row)] = row
    prior = fit_exterior_prior(train, layout)[picked]
    obj_indices = [layout.obj_indices[j] for j in picked]
    obj_emb, rec_emb = _features(processed, obj_indices, layout, floorplan)
    train_model_rec = train_rec[..., picked]
    nmi = _compute_nmi_matrix(train_model_rec.reshape(-1, m))
    coupled = np.flatnonzero(nmi.max(axis=1) >= 0.25)
    indep = np.flatnonzero(nmi.max(axis=1) < 0.12)
    train_key = _digest(day_keys["train"], _source(common_file), _source(processed / "common_embedding_map.pt"),
                        picked, support.tolist(), prior.tolist())
    sense = dict(sensor=sensor, open_exposure=open_exposure, p_det=p_det)
    splits, audit_splits, split_keys, visit_hashes = {}, {}, {}, {}
    tag = sum(map(ord, household))
    for si, name in enumerate(inputs):
        days = train_native if name == "train" else load_days(name)
        world = train if name == "train" else _stack_days(days)
        rec, relation = world["parent_rec"][..., picked], world["placement"][..., picked]
        if (rec < 0).any():
            raise ValueError(f"Unmapped physical truth in {household}/{name}")
        model_world = dict(parent_rec=rec, placement=relation, door=world["door"])
        match = (rec[..., None] == support) & valid_alt
        slot = np.where(match.any(axis=-1), match.argmax(axis=-1), -1)
        seed = [patrol_seed, tag, si]
        visits = _patrol_visits(*rec.shape[:2], r, patrol_per_step, seed)
        visit_hashes[name] = sha256(visits.tobytes()).hexdigest()
        stream_key = _digest("stage1-patrol-v2", train_key, day_keys[name], seed, sense, patrol_per_step)
        split_keys[name] = stream_key
        cache_path = None if cache is None else cache / f"patrol-{stream_key}.npz"
        history = _cached_arrays(cache_path, lambda: dict(history=make_patrol_events(
            model_world, visits, prior, support=support, valid_alt=valid_alt, rng_key=seed, **sense)))["history"]
        splits[name] = dict(rec=rec, slot=slot, history=history, door=world["door"],
                            placement=relation, visits=visits)
        alpha, seen = history[..., 0], history[..., 1]
        native_counts = np.stack([d["closed_direct_counts"] for d in days])
        true_door = np.take_along_axis(world["door"], rec.astype(np.int64), axis=2)
        checked = visits[:, :, support] & valid_alt
        audit_splits[name] = dict(
            days=len(days), steps_per_day=rec.shape[1], out_of_support=int((slot < 0).sum()),
            unknown_door_steps=int((world["door"] == UNKNOWN_DOOR).sum()),
            unknown_model_placements=int((relation == UNKNOWN_PLACEMENT).sum()),
            closed_inside_model_steps=int(((relation == INSIDE) & (true_door == CLOSED)).sum()),
            furniture_model_steps=int(((relation == INSIDE) | (relation == ON)).sum()),
            candidate_visits=int(checked.sum()), positive_hits=int(seen.sum()),
            surprise_hits=int(((alpha == 0) & (seen == 1)).sum()),
            candidate_zero_exposures=int(((alpha == 0) & checked).sum()),
            candidate_partial_exposures=int(((alpha > 0) & (alpha < 1)).sum()),
            candidate_full_exposures=int((alpha == 1).sum()),
            alpha_mean_visited=float(alpha.sum(dtype=np.float64) / max(1, checked.sum())),
            closed_direct_inside_on=native_counts.sum(axis=0).tolist(),
            first_three_closed_direct_inside_on=native_counts[:3].sum(axis=0).tolist())
    fingerprint = _digest(train_key, split_keys)
    audit = dict(public_rec_ids=list(layout.rec_ids), public_map_source="canonical inventory + train day 000",
                 public_n_sites=r, prior_source=f"first {train_days} training days", train_key=train_key,
                 paired_world=_digest(train_key, day_keys, visit_hashes), visit_hashes=visit_hashes,
                 split_keys=split_keys, sensor=sense, patrol_per_step=patrol_per_step,
                 patrol_seed=patrol_seed, fingerprint=fingerprint, splits=audit_splits)
    return dict(household=household, k_max=k_max, num_objects=m, num_receptacles=r, support=support,
                valid_alt=valid_alt, k_counts=k_counts, public_rec_ids=np.array(layout.rec_ids),
                object_node_ids=np.array([layout.node_ids[i] for i in obj_indices]),
                object_names=[f"{layout.classes[i]}#{layout.node_ids[i]}" for i in obj_indices],
                object_classes=[layout.classes[i] for i in obj_indices], obj_emb=obj_emb, rec_emb=rec_emb,
                nmi=nmi, coupled_pool=coupled, indep_pool=indep, floorplan=floorplan,
                splits=splits, train_step_activity=(splits["train"]["slot"] > 0).mean(axis=(0, 2)),
                p_ext=prior, audit=audit, fingerprint=fingerprint)


# Companion-module entry point for callers using the original HOMER loader name.
load_homer_household = load_stage1_household


@dataclass
class PairExposureStats:
    object_weight: torch.Tensor  # [B,Q,T]
    weights: torch.Tensor        # [B,Q,Q,T]
    overlap: torch.Tensor        # [B,Q,Q]
    n_eff: torch.Tensor
    has_ov: torch.Tensor
    multi: torch.Tensor


def pair_exposure_stats(events, valid_alt, valid_steps, hazard, *, p_det=1.0):
    """Soft co-observation and its hazard-discounted count, on real clock steps."""
    alpha, seen = events.unbind(-1)
    reliability = torch.maximum(alpha * p_det, seen) * valid_alt[..., None]
    object_weight = reliability.amax(2) * valid_steps[:, None, :]
    w = object_weight[:, :, None, :] * object_weight[:, None, :, :]
    overlap = w.sum(-1)
    stay = torch.zeros_like(overlap)
    n_eff = torch.zeros_like(overlap)
    has_ov = torch.zeros_like(overlap)
    multi = torch.zeros_like(overlap)
    for step, weight in enumerate(w.unbind(-1)):
        n_eff = n_eff + weight * (1.0 - stay)
        stay = torch.where(valid_steps[:, step, None, None].bool(),
                           (1.0 - hazard) * (weight + (1.0 - weight) * stay), stay)
        # Bernoulli probabilities P(N>=2), P(N>=1). Work directly in the
        # small-probability domain for rare, exterior-only placements.
        multi = multi + (has_ov - multi) * weight
        has_ov = has_ov + (1.0 - has_ov) * weight
    return PairExposureStats(object_weight, w, overlap, n_eff, has_ov, multi)


def _weighted_pair_moments(frame, stats):
    """Return E[z], E[z²], E[cos], E[cos²] with the same (unsquared) weight w."""
    e = stats.object_weight[:, :, None, :, None]
    denom = torch.where(stats.overlap > 0, stats.overlap, 1.0)[..., None, None]
    def moment(features):
        weighted = features * e
        return torch.einsum('biatd,bjctd->bijacd', weighted, weighted) / denom[..., None]

    unit = F.normalize(frame, dim=-1, eps=1e-6)
    cosine = torch.einsum('biatd,bjctd->bijact', unit, unit)
    weight = stats.weights[..., None, None, :]
    return (moment(frame), moment(frame.square()), (cosine * weight).sum(-1) / denom,
            (cosine.square() * weight).sum(-1) / denom)


def _detection_batch(batch, p_det):
    """Convert opportunity alpha to effective detection probability once, leaving hits trusted."""
    if p_det == 1:
        return batch
    alpha, seen = batch['events'].unbind(-1)
    return dict(batch, events=torch.stack((alpha * p_det, seen), dim=-1))


class Stage1VanillaForecaster(HomerVanillaForecaster):
    """Matched continuous-exposure encoder without SRF pair weights or gates."""

    def __init__(self, *args, p_det=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        if not 0 <= p_det <= 1:
            raise ValueError("p_det must be in [0, 1]")
        self.p_det = float(p_det)

    def condition_from_batch(self, batch):
        return super().condition_from_batch(_detection_batch(batch, self.p_det))


class Stage1SelectiveForecaster(HomerSelectiveForecaster):
    """SRF with continuous observation weights, retaining the upgrade3 parameter layout."""

    def __init__(self, *args, p_det=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        if not 0 <= p_det <= 1:
            raise ValueError("p_det must be in [0, 1]")
        self.p_det = float(p_det)

    def condition_from_batch(self, batch):
        batch = _detection_batch(batch, self.p_det)
        valid_alt, valid_steps = batch['valid_alt'], batch['valid_steps']
        events = batch['events'] * valid_steps[:, None, None, :, None] * valid_alt[..., None, None]
        mask = valid_alt.to(events.dtype).unsqueeze(-1)
        h = self.backbone(batch)
        unary = self.unary(h).squeeze(-1).masked_fill(~valid_alt, -1e9)
        count = mask.sum(2, keepdim=True).clamp_min(1)
        keys = self.match((h - (h * mask).sum(2, keepdim=True) / count) * mask) * mask
        others = events.sum(2, keepdim=True) - events
        frame = self.frame(torch.cat((events, others), dim=-1)) * mask.unsqueeze(-2)
        frame = (frame - frame.sum(2, keepdim=True) / count.unsqueeze(-2)) * mask.unsqueeze(-2)
        stats = pair_exposure_stats(events, valid_alt, valid_steps,
                                    self.logit_hazard.sigmoid().clamp(0.01, 0.95))
        relations, gate = self._relations_and_gate(keys, frame, stats, valid_alt)
        return unary, keys, unary.new_zeros(len(unary)), relations * gate[..., None, None], gate, valid_alt

    def _relations_and_gate(self, keys, frame, stats, valid_alt):
        q = keys.shape[1]
        off_diag = ~torch.eye(q, dtype=torch.bool, device=keys.device)[None]
        pair_valid = valid_alt[:, :, None, :, None] & valid_alt[:, None, :, None, :] & off_diag[..., None, None]
        pair_cnt = pair_valid.sum(dim=(-1, -2)).clamp_min(1)
        sync, sync_sq, c_mean, c_sq = _weighted_pair_moments(frame, stats)
        has_ov, multi = stats.has_ov, stats.multi
        sync_std = (torch.sqrt((sync_sq - sync.square()).clamp_min(0) + 1e-6) - 1e-3) * multi[..., None, None, None]

        common = keys[:, :, None, :, None, :] * keys[:, None, :, None, :, :]
        log_count = stats.n_eff.log1p()
        ov_feat = torch.stack((log_count, has_ov), dim=-1)[..., None, None, :].expand(*common.shape[:-1], 2)
        raw = _center_relations_masked(
            self.pair_score(torch.cat((common, sync, sync_std, ov_feat), dim=-1)).squeeze(-1), valid_alt)
        c_abs = (c_mean.abs() * pair_valid).sum((-2, -1)) / pair_cnt * has_ov
        c_disp = ((torch.sqrt((c_sq - c_mean.square()).clamp_min(0) + 1e-6) - 1e-3)
                  * pair_valid).sum((-2, -1)) / pair_cnt * multi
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


def exposure_update(prior, alpha, seen, *, p_det=1.0, fallback=None):
    """Condition independent categorical rows on physical positive detections / misses.

    Inputs have shape [..., R]. A detection identifies a receptacle, including
    rare external placements absent from the training exposure calibration.
    A zero-mass miss branch retries the fallback prior with the same likelihood.
    """
    prior, alpha, seen = np.broadcast_arrays(np.asarray(prior, dtype=np.float64),
                                              np.asarray(alpha), np.asarray(seen))
    if not 0 <= p_det <= 1 or not np.isfinite(alpha).all() or ((alpha < 0) | (alpha > 1)).any():
        raise ValueError("detection probability and exposure must be in [0, 1]")
    if not np.isfinite(prior).all() or (prior < 0).any():
        raise ValueError("prior must contain finite non-negative weights")
    if ((seen != 0) & (seen != 1)).any() or (seen.sum(axis=-1) > 1).any():
        raise ValueError("at most one binary detection per object and step")
    likelihood = 1 - alpha.astype(np.float64) * p_det
    posterior = np.where(seen.any(axis=-1, keepdims=True), seen, prior * likelihood)
    total = posterior.sum(axis=-1, keepdims=True)
    if (total == 0).any() and fallback is not None:
        fallback = np.asarray(fallback, dtype=np.float64)
        if not np.isfinite(fallback).all() or (fallback < 0).any():
            raise ValueError("fallback must contain finite non-negative weights")
        posterior = np.where(total == 0, fallback * likelihood, posterior)
        total = posterior.sum(axis=-1, keepdims=True)
    if (total == 0).any():
        raise ValueError("all physical states ruled out by evidence")
    return posterior / total


class ECROMHMMFilter:
    """Train-only longitudinal HMM with a full public-map state space.

    physical_marginals returns probabilities on the map (including OOS).
    marginals/sample are adapters conditional on being in modeled K-slot support.
    History normally contains only observations available to the neural models.
    """
    def __init__(self, data, *, trans_smooth=1.0, tod_blend=.08, dock_gap=0,
                 clock_blind=False, p_det=1.0):
        if trans_smooth <= 0 or not 0 <= tod_blend <= 1 or not 0 <= p_det <= 1 or dock_gap < 0:
            raise ValueError("invalid HMM transition, blend, detection probability or dock gap")
        self.p_det = float(p_det)
        self.support = np.asarray(data['support'])
        self.valid_alt = np.asarray(data['valid_alt'], dtype=bool)
        self.k_counts = self.valid_alt.sum(1)
        self.num_receptacles = int(data['num_receptacles'])
        self.physical_data = dict(splits={'train': {'slot': data['splits']['train']['rec']}},
                             k_max=self.num_receptacles,
                             k_counts=np.full(len(self.support), self.num_receptacles),
                             valid_alt=np.ones((len(self.support), self.num_receptacles), dtype=bool))
        self.dynamics = LongitudinalHMMFilter(self.physical_data, trans_smooth=trans_smooth,
                                              tod_blend=tod_blend, dock_gap=dock_gap,
                                              clock_blind=clock_blind)

    def physical_marginals(self, day_history, query, t, *, window=48, events_on_map=False):
        """Filter to and including t. Omit dock_gap trailing observations, retaining dynamics.

        Supply [T,M,K,2] slot history or explicitly select [T,M,R,2] map order
        with events_on_map=True. Padded slots never write over a physical state.
        """
        query = np.asarray(query, dtype=np.int64)
        if not 0 <= t < len(day_history) or window < 1:
            raise ValueError("history endpoint and window must span a nonempty valid range")
        model = self.dynamics
        start = max(0, t + 1 - window)
        cutoff = t - model.dock_gap
        stationary = model.stat_prob[query]
        if model.clock_blind:
            posterior = stationary.copy()
        else:
            posterior = (model.init_prob[query] if start == 0 else model.tod_prob[start, query]).copy()
        transition = model.trans[query]
        row, slot = np.nonzero(self.valid_alt[query])
        rec = self.support[query[row], slot]
        expected_dim = self.num_receptacles if events_on_map else self.valid_alt.shape[1]
        if day_history.ndim != 4 or day_history.shape[2:] != (expected_dim, 2):
            raise ValueError("history must have shape [T,M,R,2] or [T,M,K,2] in the requested coordinates")
        observed = np.zeros((*posterior.shape, 2), dtype=day_history.dtype)
        for step in range(start, t + 1):
            reference = stationary if model.clock_blind else model.tod_prob[step, query]
            if step > start:
                posterior = ((1 - model.tod_blend) * np.einsum('qi,qir->qr', posterior, transition) +
                             model.tod_blend * reference)
            if step <= cutoff:
                if events_on_map:
                    observed = day_history[step, query]
                else:
                    observed[row, rec] = day_history[step, query[row], slot]
                if observed.any():
                    posterior = exposure_update(posterior, observed[..., 0], observed[..., 1],
                                                p_det=self.p_det, fallback=reference)
        return posterior

    def marginals(self, day_history, query, t, *, window=48):
        physical = self.physical_marginals(day_history, query, t, window=window)
        query = np.asarray(query)
        valid = self.valid_alt[query]
        projected = np.zeros_like(self.support[query], dtype=np.float64)
        row, slot = np.nonzero(valid)
        projected[row, slot] = physical[row, self.support[query[row], slot]]
        mass = projected.sum(1, keepdims=True)
        if (mass == 0).any():
            raise ValueError("all viable states are outside modeled support; use physical_marginals")
        return projected / mass

    def sample(self, day_history, query, t, *, samples=1024, window=48, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        probabilities = self.marginals(day_history, query, t, window=window)
        return np.column_stack([rng.choice(len(p), size=samples, p=p) for p in probabilities])


class _CachedExposureForest(LongitudinalChowLiuForest):
    """Bound time-local train co-occurrence tables to avoid a dense T×M²×R² cache."""

    def __init__(self, data, hmm_filter, **kwargs):
        super().__init__(data, hmm_filter, **kwargs)
        self._pair_cache = OrderedDict()

    def _pair_stats(self, obj_i, obj_j, t):
        key = (obj_i, obj_j, None if self.clock_blind else t)
        if key in self._pair_cache:
            self._pair_cache.move_to_end(key)
        else:
            self._pair_cache[key] = super()._pair_stats(obj_i, obj_j, t)
            if len(self._pair_cache) > 256:
                self._pair_cache.popitem(last=False)
        return self._pair_cache[key]


class Stage1ChowLiuForest(_CachedExposureForest):
    """Train-only Chow-Liu forests using exposure-filtered HMM evidence.

    For physical evaluation, sample_physical uses full-map training counts,
    unaries and indices, preserving OOS-only posteriors and hard evidence.
    sample retains the legacy index convention, conditional on modeled support.
    """
    def __init__(self, data, hmm_filter, **kwargs):
        super().__init__(data, hmm_filter, **kwargs)
        self.physical_forest = _CachedExposureForest(
            hmm_filter.physical_data, SimpleNamespace(marginals=hmm_filter.physical_marginals), **kwargs)

    def sample_physical(self, day_history, query, t, *, samples=1024, window=48, rng=None):
        return self.physical_forest.sample(day_history, query, t, samples=samples, window=window, rng=rng)
