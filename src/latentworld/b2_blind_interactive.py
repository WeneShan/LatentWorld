"""Self-contained blind B2 collection from the bundled SGM graph prior; public CPU node features."""
from collections import Counter
import fcntl
from functools import lru_cache
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sys
import tempfile
from threading import RLock
from types import SimpleNamespace
from unittest.mock import patch
from uuid import UUID

import numpy as np
import torch

from .common import digest, sensor
from .complex_routines import ComplexHouseholdRoutines, FAMILIES_V2, complex_public_inspections, complex_search_tasks

_VENDOR = Path(__file__).resolve().parents[2] / "vendor" / "sgm"
_PRIOR = _VENDOR / "priors" / "detailed_prior_graph.pickle"
_VENDOR_RNG_LOCK = RLock()
_GENERATION_FIELDS = ("schema", "rooms", "per_room", "sites", "objects", "initial_per_site",
                      "capacity", "group_size", "candidates_per_object", "mixed_coupled_size",
                      "steps", "inspections", "times", "redraw", "query_seed")


@lru_cache(maxsize=1)
def _sgm():
    # Import only the vendored CPU graph implementation. The full SGM worker changes
    # cwd, loads an agent experiment, and requires its own trained model assets.
    sys.path.insert(0, str(_VENDOR))
    try:
        from memsearch import graphs, scene
    finally:
        sys.path.remove(str(_VENDOR))
    if not Path(graphs.__file__).resolve().is_relative_to(_VENDOR):
        raise RuntimeError("B2 requires the repository's vendored SGM graph implementation")
    return graphs, scene, graphs.load_graph(_PRIOR)


def _positive_edges(node, kind):
    return [e for e in node.get_edges_from_me()
            if e.node2.type == kind and e.prob is not None and np.isfinite(e.prob) and e.prob > 0]


def _usable_object_mass(site, kind):
    # The sampler makes a dict keyed by CHILD, so its last parallel edge wins.
    # An earlier positive edge is insufficient to make random.choices valid.
    edges = site.get_edges_from_me()
    weights = {edge.node2: edge.prob for edge in edges}
    return (all(child.type == kind and weight is not None and np.isfinite(weight) and weight >= 0
                for child, weight in weights.items()) and sum(weights.values()) > 0)


def _sample_scene(seed, cfg):
    graphs, scene_module, prior = _sgm()
    from memsearch import util
    kind = graphs.NodeType
    rng = random.Random(seed)
    uuid_rng = random.Random(seed + 700000)
    with _VENDOR_RNG_LOCK:
        effective = scene_module.copy_priors_with_noise(
            priors_graph=prior, scene_random_seed=rng.random(), normalize_probs_to_nodes=False,
            normalize_probs_from_nodes=False, priors_noise=.25, sparsity_level=.25)
    # get_children_nodes() converts an identity-hashed set to a list in the vendor.
    # Only this fresh per-house graph is affected by the canonical ordering below.
    for node in effective.nodes:
        children = sorted(node.get_children_nodes(), key=lambda child: child.unique_id)
        node.get_children_nodes = lambda children=children: children
    rooms = effective.get_nodes(kind.ROOM)
    if len(rooms) != cfg["rooms"] or cfg["sites"] != len(rooms) * cfg["per_room"]:
        raise ValueError("B2 requires a complete four-room public layout")
    layout = {}
    for room in rooms:
        # The vendor takes the FIRST child matching each requested furniture LABEL.
        # Test the weights of precisely that instance, even for duplicate labels.
        children = {}
        for child in room.get_children_nodes():
            children.setdefault(child.label, child)
        eligible = [edge for edge in _positive_edges(room, kind.FURNITURE)
                    if "chair" not in edge.node2.category and "chair" not in children[edge.node2.label].category
                    and _usable_object_mass(children[edge.node2.label], kind.OBJECT)]
        if not eligible:
            raise ValueError(f"No positive furniture-to-object placement prior in {room.label}")
        chosen = rng.choices(eligible, weights=[edge.prob for edge in eligible], k=cfg["per_room"])
        layout[room.label] = dict(Counter(edge.node2.label for edge in chosen))
    sampler = scene_module.PriorsSceneSampler(prior, min_rooms=cfg["rooms"], max_rooms=cfg["rooms"],
                                              min_objects=cfg["initial_per_site"], max_objects=cfg["initial_per_site"],
                                              room_layout=layout)
    sampler.current_priors_graph = effective
    # Vendor functions use module-level RNG references. Scope and restore those
    # references rather than changing Python's global RNG state or uuid.uuid4.
    uuid_source = SimpleNamespace(uuid4=lambda: UUID(int=uuid_rng.getrandbits(128)))
    with _VENDOR_RNG_LOCK, patch.object(scene_module, "random", rng), patch.object(util, "random", rng), \
            patch.object(graphs, "uuid", uuid_source):
        scene = scene_module.Scene(sampler.sample_scene_graph())  # effective prior was noised exactly once
    sampled_rooms = scene.scene_graph.get_nodes(kind.ROOM)
    rng.shuffle(sampled_rooms)
    furniture = []
    for room in sampled_rooms:
        sites = sorted((n for n in room.get_children_nodes() if n.type == kind.FURNITURE), key=lambda n: n.unique_id)
        if len(sites) != cfg["per_room"]:
            raise ValueError("Incomplete room sampled from the SGM prior")
        rng.shuffle(sites)
        furniture.extend(sites)
    objects = scene.scene_graph.get_nodes(kind.OBJECT)
    rng.shuffle(objects)
    if len(objects) != cfg["objects"] or any(len(s.get_children_nodes()) != cfg["initial_per_site"] for s in furniture):
        raise ValueError("SGM object inventory disagrees with furniture load")
    static = [n for n in scene.scene_graph.nodes if n.type != kind.OBJECT]
    aliases, ranks = {}, Counter()
    for node in static:
        prefix = "location" if node.type == kind.FURNITURE else node.type.value
        aliases[node.unique_id] = f"{prefix} {ranks[prefix]:02}"
        ranks[prefix] += 1
    context = dict(nodes=[dict(id=aliases[n.unique_id], label=n.label, category=n.category,
                               description=n.description, type=n.type.value) for n in static],
                   edges=[dict(source=aliases[n.unique_id], target=aliases[e.node2.unique_id], relation=e.type.value)
                          for n in static for e in n.get_edges_from_me() if e.node2.type != kind.OBJECT])
    relations = [obj.get_edges_to_me()[0].type for obj in objects]
    return scene, furniture, objects, relations, context, aliases


def generate_b2_house(seed, cfg, family):
    """Run the original inspect -> hidden advance -> next-location target order on SGM scene edges."""
    scene, furniture, objects, relations, context, aliases = _sample_scene(seed, cfg)
    sites = {site: i for i, site in enumerate(furniture)}
    candidates = [aliases[site.unique_id] for site in furniture]
    inventory = [dict(label=o.label, category=o.label, description=f"instance_{i:02}_{o.label}")
                 for i, o in enumerate(objects)]
    groups, queries = complex_search_tasks(cfg, seed, cfg["steps"])
    rng = np.random.default_rng(seed + 100000)
    routine = ComplexHouseholdRoutines(groups, len(furniture), family, rng, k=cfg["candidates_per_object"],
                                       mixed_coupled=cfg["mixed_coupled_size"])
    patrol = np.random.default_rng(seed + 200000)
    # Each dynamic node has exactly one furniture parent.
    def locations():
        parents = [obj.get_edges_to_me() for obj in objects]
        if any(len(edges) != 1 for edges in parents):
            raise ValueError("An SGM object must have exactly one parent after each move")
        return np.array([sites[edges[0].node1] for edges in parents])

    def move(old, dest):
        for j in np.flatnonzero(old != dest):
            scene.move_object(objects[j], furniture[old[j]], furniture[dest[j]], relations[j])
        actual = locations()
        if not np.array_equal(actual, dest) or np.bincount(actual, minlength=len(furniture)).max() > cfg["capacity"]:
            raise ValueError("SGM move violated the registered B2 location or capacity")
        return actual

    loc = move(locations(), routine.locations())
    initial = loc.tolist()
    windows, steps, targets = [], [], []
    changes = 0
    resets = [t + 1 in cfg["times"] for t in range(cfg["steps"])]
    for reset in resets:
        visited = patrol.choice(len(furniture), cfg["inspections"], replace=False)
        window = []
        for site in visited:
            location = candidates[site]
            records = [dict(inventory[j], object_id=inventory[j]["description"], relation=relations[j].value)
                       for j in np.flatnonzero(loc == site)]
            event = sensor({location: records}, location, seed, len(steps) + 1, probability=1.)
            window.append(len(steps))
            steps.append({"observation": event})
        windows.append(window)
        dest = routine.advance(rng, 1. if reset else cfg["redraw"])
        changes += int(np.count_nonzero(dest != loc))
        loc = move(loc, dest)
        targets.append(loc.tolist())
    public = dict(seed=seed, context=context, candidates=candidates, objects=inventory, steps=steps,
                  windows=windows, queries=queries, support=routine.support.tolist(), reset=resets)
    labels = dict(initial=initial, target=targets, changes=changes, fallback=0, **routine.private_metadata())
    return public, labels


def _topology(tape):
    nodes = {node["id"]: node for node in tape["context"]["nodes"]}
    candidates = tape["candidates"]
    if len(candidates) != 24 or len(set(candidates)) != 24:
        raise ValueError("A B2 public map must have 24 distinct candidate furniture sites")
    parents = {}
    for edge in tape["context"]["edges"]:
        a, b = edge["source"], edge["target"]
        if edge["relation"] == "contains" and nodes[a]["type"] == "room" and nodes[b]["type"] == "furniture":
            if b in parents:
                raise ValueError(f"Multiple room edges for public furniture {b}")
            parents[b] = a
    if set(parents) != set(candidates):
        raise ValueError("Public room containment edges do not cover the candidate inventory")
    rooms = [parents[site] for site in candidates]
    _, counts = np.unique(rooms, return_counts=True)
    if counts.tolist() != [6] * 4:
        raise ValueError("B2 requires six public furniture nodes in each of four rooms")
    return nodes, rooms


def cost_maps(tape):
    """Metres on the public 4-room tree. Matrices follow candidates' order, hub last (index 24)."""
    _, rooms = _topology(tape)
    room = np.asarray(rooms)
    r = len(room)
    dist = np.zeros((r+1, r+1), dtype=np.float64)
    dist[:r, :r] = np.where(room[:, None] == room[None, :], 2*1.75, 2*(1.75+3.5))
    dist[:r, r] = dist[r, :r] = 1.75 + 3.5
    np.fill_diagonal(dist, 0.)
    return {"unit_check": np.zeros_like(dist), "room_travel": dist}


def _hashed(tokens):
    out = np.zeros(16, dtype=np.float32)
    for token in tokens:
        key = hashlib.sha256(token.encode("utf8")).digest()
        out[int.from_bytes(key[:8], "big") % 16] += (1 if key[8] % 2 else -1)
    norm = np.linalg.norm(out)
    return out / max(1., norm)


def _semantic(row, kind):
    return _hashed((f"type/{kind}", f"label/{row['label']}", f"category/{row['category']}"))


def encode_public_nodes(tape, *, through_step=None):
    """Return causal float32 object/furniture tensors [time,node,48].

    Coordinates 0:16 hash public labels/categories; 16:32 hash legal neighbors and
    room classes. Coordinates 32:48 hold four half-lives (1,4,16,64) of four
    public signals. Object signals are coverage, hit, changed last-seen site,
    and last-seen site inspected empty. Site signals are visit, observed load/8,
    inspected empty, and changed occupant set since its previous inspection.
    """
    nodes, rooms = _topology(tape)
    candidates, inventory = tape["candidates"], tape["objects"]
    support = np.asarray(tape["support"], dtype=np.int64)
    m, k = support.shape
    r = len(candidates)
    if m != len(inventory) or (support < 0).any() or (support >= r).any():
        raise ValueError("Invalid public object support")
    adjacency = np.zeros((m, r), dtype=bool)
    adjacency[np.arange(m)[:, None], support] = True
    if not np.all(adjacency.sum(axis=1) == k):
        raise ValueError("Duplicate legal site within an object's public support")
    obj_static, site_static = [], []
    for obj, sites in zip(inventory, support):
        context = [token for s in sites for token in (f"site/{nodes[candidates[s]]['category']}",
                                                       f"room/{nodes[rooms[s]]['category']}")]
        obj_static.append(np.concatenate((_semantic(obj, "object"), _hashed(context))))
    for s, site in enumerate(candidates):
        context = [f"room/{nodes[rooms[s]]['category']}"]
        context += [f"object/{inventory[i]['category']}" for i in np.flatnonzero(adjacency[:, s])]
        site_static.append(np.concatenate((_semantic(nodes[site], "furniture"), _hashed(context))))
    windows = tape["windows"]
    if through_step is not None:
        if not 0 <= through_step < len(windows):
            raise IndexError("through_step outside the public timeline")
        windows = windows[:through_step + 1]
    # Only these five public fields enter inspection decoding. No query, calendar, or family metadata.
    history = complex_public_inspections(dict(support=support, candidates=candidates, objects=inventory,
                                              steps=tape["steps"], windows=windows))
    nodes_static = np.array(obj_static + site_static)
    result = np.empty((len(windows), m+r, 48), dtype=np.float32)
    result[..., :32] = nodes_static
    last_seen = np.full(m, -1, dtype=np.int64)
    previous = np.full((m, r), -1, dtype=np.int8)
    obj_ix = np.arange(m)
    decay = np.exp2(-1 / np.array([1., 4., 16., 64.], dtype=np.float32))
    trace = np.zeros((m+r, 4, 4), dtype=np.float32)
    for t, snapshot in enumerate(history):
        observed = np.zeros((m, r), dtype=bool)
        hit = np.zeros_like(observed)
        observed[obj_ix[:, None], support] = snapshot[..., 0]
        hit[obj_ix[:, None], support] = snapshot[..., 1]
        present = hit.any(axis=1)
        site = hit.argmax(axis=1)
        known = last_seen >= 0
        last = np.maximum(last_seen, 0)
        object_signals = np.column_stack((observed.sum(axis=1) / k, present,
                                          present & known & (site != last_seen),
                                          known & observed[obj_ix, last] & ~hit[obj_ix, last]))
        last_seen[present] = site[present]
        visits = observed.any(axis=0)
        count = hit.sum(axis=0)
        changed = ((previous >= 0) & observed & (hit != previous)).any(axis=0)
        site_signals = np.column_stack((visits, count / 8., visits & (count == 0), changed))
        previous[observed] = hit[observed]
        signals = np.vstack((object_signals, site_signals)).astype(np.float32)
        trace = decay * trace + (1. - decay) * signals[..., None]
        result[t, :, 32:] = trace.reshape(m+r, 16)
    return dict(objects=torch.from_numpy(result[:, :m].copy()), furniture=torch.from_numpy(result[:, m:].copy()))


def _json_bytes(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _sha(contents):
    return hashlib.sha256(contents).hexdigest()


def _write(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        try:
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(stream.name, path)
        finally:
            Path(stream.name).unlink(missing_ok=True)


def _valid(path, checksum):
    return checksum is not None and path.exists() and _sha(path.read_bytes()) == checksum


def prepare_split(dataset, node_cache, split, count, offset, cfg):
    """Materialize prefixes dataset/split/id/controlled and node_cache/split/id.pt atomically.

    A per-house file lock covers verification, regeneration and publishing the completion
    marker. Prior/collector changes require a new cache directory. Incomplete writes and
    missing/corrupted individual shards can be safely retried with the same configuration.
    """
    if split not in ("train", "val", "test") or count < 1:
        raise ValueError("Expected a nonempty B2 train/val/test split")
    signature = digest([dict((k, cfg[k]) for k in _GENERATION_FIELDS), _sha(_PRIOR.read_bytes()),
                        _sha(Path(__file__).read_bytes()), split, offset])
    base = Path(dataset) / split
    prefixes = []
    for i in range(count):
        seed = offset + i
        family = FAMILIES_V2[i % 3]
        prefix = base / str(seed) / "controlled"
        prefix.parent.mkdir(parents=True, exist_ok=True)
        public_path = prefix.with_suffix(".public.json.gz")
        label_path = prefix.with_suffix(".labels.json.gz")
        node_path = Path(node_cache) / split / f"{seed}.pt"
        marker_path = prefix.parent / "complete.json"
        with (prefix.parent / ".cache.lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            marker = json.loads(marker_path.read_bytes()) if marker_path.exists() else {}
            if marker and marker.get("protocol") != signature:
                raise ValueError(f"Incompatible B2 generation protocol under {prefix.parent}")
            hashes = dict(marker.get("sha256", {}))
            if not (_valid(public_path, hashes.get(public_path.name)) and _valid(label_path, hashes.get(label_path.name))):
                tape, labels = generate_b2_house(seed, cfg, family)
                for path, rows in ((public_path, tape), (label_path, labels)):
                    payload = gzip.compress(_json_bytes(rows), mtime=0)
                    _write(path, payload)
                    hashes[path.name] = _sha(payload)
            if not _valid(node_path, hashes.get(node_path.name)):
                features = encode_public_nodes(json.loads(gzip.decompress(public_path.read_bytes())))
                buffer = io.BytesIO()
                torch.save(features, buffer)
                payload = buffer.getvalue()
                _write(node_path, payload)
                hashes[node_path.name] = _sha(payload)
            final = dict(seed=seed, family=family, protocol=signature, sha256=hashes)
            if marker != final:
                _write(marker_path, _json_bytes(final))
        prefixes.append(prefix)
    manifest = dict(protocol=signature, layouts=count, offset=offset, steps=cfg["steps"],
                    schema=cfg["schema"], arms=["controlled"])
    _write(base / "manifest.json", _json_bytes(manifest))
    return prefixes
