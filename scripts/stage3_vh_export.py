"""Export native HOMER+ snapshots and three physically grounded, offline VirtualHome scripts."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from latentworld.homer_stage1 import _day_inputs, _grid_frames

METHODS = ('srf', 'srf_shuffled', 'ecrom_hmm')
DEFAULT_TEMPLATE = Path(__file__).resolve().parents[2] / 'datasets/rail_tasksim_homer/example_graphs/CustomScene2_graph.json'


def _sha(content):
    return hashlib.sha256(content).hexdigest()


def _node_map(graph):
    nodes = {n['id']: n for n in graph['nodes']}
    if len(nodes) != len(graph['nodes']):
        raise ValueError('Duplicate native node ID in VirtualHome scene')
    return nodes


def merge_native_frame(template, first_frame, frame):
    """Use first-frame membership for both template nodes and incident edges (process_data.py:293-299)."""
    existing = _node_map(first_frame)
    template_nodes = _node_map(template)
    constants = set(template_nodes)-set(existing)
    nodes = list(frame['nodes']) + [n for n in template['nodes'] if n['id'] in constants]
    nodes.sort(key=lambda n: n['id'])
    edges = list(frame['edges']) + [e for e in template['edges']
                                    if e['from_id'] in constants or e['to_id'] in constants]
    graph = dict(nodes=nodes, edges=edges)
    present = _node_map(graph)
    if any(e['from_id'] not in present or e['to_id'] not in present for e in edges):
        raise ValueError('Dangling native edge after first-frame template merge')
    return graph


def read_native_vh_frame(homer_root, task):
    """Return first and aligned native frames; independently confirm physical targets on the processed grid."""
    hh, d, t = task['household'], int(task['day']), int(task['step'])
    if hh not in ('HouseholdA','HouseholdB','HouseholdC') or task.get('split','test') != 'test':
        raise ValueError('VirtualHome exports require held-out HOMER+ test episodes')
    inputs = _day_inputs(Path(homer_root)/hh, 'test')
    if not 0 <= d < len(inputs):
        raise ValueError('Unknown test day')
    raw_file, processed = inputs[d]
    raw_bytes = raw_file.read_bytes()
    raw = json.loads(raw_bytes)
    pt = torch.load(processed, map_location='cpu', weights_only=False)
    grid = np.asarray(pt['times'],dtype=np.float32)
    if not 0 <= t < len(grid) or len(raw['times']) != len(raw['graphs']):
        raise ValueError('Invalid native time/frame inventory')
    index = int(_grid_frames(raw['times'], grid)[t])
    ids = list(pt['node_ids'])
    locs = np.asarray(task['public_rec_ids'],dtype=int)
    sites = set(locs.tolist())
    edges = np.asarray(pt['edges'][t])
    for obj, r in zip(task['query'], task['truth'], strict=True):
        here = ids.index(int(obj))
        for _ in ids:
            parents = np.flatnonzero(edges[here])
            if len(parents) != 1:
                raise ValueError(f'Ambiguous processed physical parent of {obj}')
            parent = int(parents[0])
            if ids[parent] in sites:
                here = parent
                break
            if parent == here or ids[parent] == -1:
                raise ValueError(f'No static physical site for native object {obj}')
            here = parent
        else:
            raise ValueError(f'Cyclic parent chain for native object {obj}')
        if ids[here] != int(locs[r]):
            raise ValueError(f'Export truth differs from processed grid for native object {obj}')
    return raw['graphs'][0], raw['graphs'][index], dict(
        routine_path=str(raw_file), routine_sha256=_sha(raw_bytes), processed_path=str(processed),
        processed_sha256=_sha(processed.read_bytes()), frame_index=index, grid_time=float(grid[t]),
        raw_time=float(raw['times'][index]), frame_count=len(raw['graphs']),
        alignment='last float32 raw time <= processed ten-minute grid time, including equal-time ties')


def _ancestors(node, placements):
    seen, work = {node}, [node]
    while work:
        for parent in placements.get(work.pop(), ()):
            if parent not in seen:
                seen.add(parent)
                work.append(parent)
    return seen


def _policy_script(method, row, task, nodes, placements):
    if row['asks'] != 0 or not row['found_all'] or 'trace' not in row:
        raise ValueError(f'{method} requires the complete physically verified no-ask trace')
    sites = np.asarray(task['public_rec_ids'],dtype=int)
    objects = np.asarray(task['query'],dtype=int)
    truth = np.asarray(task['truth'],dtype=int)
    if (len(set(objects)) != len(objects) or len(set(sites)) != len(sites) or truth.shape != objects.shape
            or np.any((truth < 0)|(truth >= len(sites)))):
        raise ValueError('Invalid native query/physical site mapping')
    for obj, site in zip(objects, sites[truth]):
        if obj not in nodes or site not in _ancestors(int(obj),placements):
            raise ValueError(f'Native placement does not ground query object {obj} at site {site}')
    opened, actions, visits = set(), [], []
    found = np.zeros(len(objects),dtype=bool)
    pos, distance = int(task['hub']), 0.
    dist = np.asarray(task['dist'],dtype=float)

    def append(action,nid):
        actions.append(f"[{action}] <{nodes[nid]['class_name']}> ({nid})")

    for i, event in enumerate(row['trace'], 1):
        if event['action'] != 'visit' or int(event['visits']) != i:
            raise ValueError(f'{method} contains a non-visit or nonsequential visit')
        new = int(event['pos'])
        if not 0 <= new < len(sites):
            raise ValueError('Trace visits a modeled hub/center or unknown native site')
        native_id = int(sites[new])
        node = nodes[native_id]
        append('WALK',native_id)
        closed = ('CAN_OPEN' in (node.get('properties') or []) and
                  'CLOSED' in (node.get('states') or []) and native_id not in opened)
        if closed:
            append('OPEN',native_id)
            opened.add(native_id)
        hits = (truth == new) & ~found
        found |= hits
        if not np.array_equal(found,event['found']):
            raise ValueError(f'{method} found flags disagree with native targets at visit {i}')
        for obj in objects[hits]:
            append('FIND', int(obj))
        distance += float(dist[pos,new])
        pos = new
        if not np.isclose(distance,event['travel_meters'],rtol=0.,atol=1e-8):
            raise ValueError(f'{method} travel differs from physical trace at visit {i}')
        rooms = sorted(int(j) for j in _ancestors(native_id,placements) if nodes[j]['category'] == 'Rooms')
        visits.append(dict(visit=i,site_index=new,node_id=native_id,class_name=node['class_name'],
                           category=node['category'],room_node_ids=rooms, opened=closed,
                           found_node_ids=objects[hits].tolist(), travel_meters=distance))
    total = distance + len(visits)
    if not (found.all() and len(visits)==row['visits']
            and np.isclose(distance,row['travel_meters'],atol=1e-8,rtol=0.)
            and np.isclose(total,row['total_cost'],atol=1e-8,rtol=0.)):
        raise ValueError(f'{method} script and recorded cost disagree')
    return ('\n'.join(actions)+'\n').encode(), dict(
        script=f'actions_{method}.txt', visits=len(visits), travel_meters=distance,
        inspection_fees=len(visits), asks=0, ask_fees=0, total_cost=total, visit_trace=visits)


def _encoded(obj):
    return (json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()


def _atomic_write(path, content):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as temp:
        tmp = Path(temp.name)
    try:
        tmp.write_bytes(content)
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def export_vh_case(out_dir, *, template_path, homer_root, task, policy_rows, case_reason, raw_override=None):
    """Write one verified replay bundle. raw_override=(first, aligned, provenance) is for synthetic smoke."""
    if set(policy_rows) != set(METHODS):
        raise ValueError('Expected SRF, its shuffled control and ECROM-HMM no-ask traces')
    first, frame, frame_meta = read_native_vh_frame(homer_root,task) if raw_override is None else raw_override
    template_path = Path(template_path)
    template_bytes = template_path.read_bytes()
    graph = merge_native_frame(json.loads(template_bytes), first, frame)
    nodes = _node_map(graph)
    placements = {}
    for e in graph['edges']:
        if e['relation_type'] in ('INSIDE','ON'):
            placements.setdefault(e['from_id'],set()).add(e['to_id'])
    policies, files = {}, {'init_graph.json': _encoded(graph)}
    for method in METHODS:
        script, policies[method] = _policy_script(method,policy_rows[method],task,nodes,placements)
        files[f'actions_{method}.txt'] = script
    files['actions_baseline.txt'] = files['actions_srf_shuffled.txt']
    truth = np.asarray(task['public_rec_ids'])[np.asarray(task['truth'],dtype=int)]
    manifest = dict(scene=1, scene_id=1, scene_name='TestScene2', template_name='CustomScene2', template_path=str(template_path),
                    template_sha256=_sha(template_bytes), synthetic_fixture=raw_override is not None,
                    household=task['household'], day=int(task['day']), step=int(task['step']),
                    episode_id=int(task['episode_id']), seed=int(task['seed']), selection=case_reason,
                    frame=frame_meta, graph_nodes=len(graph['nodes']), graph_edges=len(graph['edges']),
                    query_node_ids=[int(j) for j in task['query']], target_site_node_ids=truth.tolist(),
                    baseline_script='actions_baseline.txt', baseline_method='srf_shuffled',
                    script_format='VirtualHome v1.0.0 native ([ACTION] <class_name> (node_id), no <char0> prefix)',
                    policies=policies, sha256={name:_sha(data) for name,data in files.items()},
                    unity_tested=False,
                    usage='Reset Unity scene index 1, pass init_graph.json directly to expand_scene, '
                          'then pass one actions file as a list of lines to render_script.',
                    limitations='Offline native-node alignment and action/cost checks only. '
                                'Travel uses the HOMER+ floorplan metric from its modeled hallway hub. '
                                'Unity navigation, physical interactions, prefab placement and rendering are untested. '
                                'FIND records a confirmed target. Each physical visit costs one inspection unit.')
    files['vh_bundle_manifest.json'] = _encoded(manifest)
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    for name,data in files.items():
        _atomic_write(directory/name,data)
    return manifest
