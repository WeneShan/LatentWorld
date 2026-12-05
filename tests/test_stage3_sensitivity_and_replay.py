"""Stage 3 topology, reproducibility, headless frame and local VirtualHome export contracts."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'),str(ROOT/'src'),str(ROOT/'.deps/discrete_flow')]


def test_cpu_smoke_spawn_resume(tmp_path):
    import gzip
    dest = tmp_path/'scan'
    def launch(workers):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                   OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', MPLCONFIGDIR=str(tmp_path/'mpl'))
        result = subprocess.run([sys.executable,'-B',str(ROOT/'scripts/run_stage3_sensitivity_and_replay.py'),
                     '--run',str(dest),'--cpu-smoke','--eval-workers',str(workers)],cwd=ROOT,env=env,
                     capture_output=True,text=True,timeout=240)
        assert result.returncode == 0, result.stdout + result.stderr
    launch(1)
    required = ['stage3_report.md','stage3_sensitivity_summary.json','stage3_case_selection.json',
                'stage3_protocol.json','stage3_figure_manifest.json']
    for base in ('stage3_b2_case','stage3_homer_case','stage3_overview_figure'):
        for ext,signature in (('pdf',b'%PDF'),('svg',b'<svg'),('png',b'\x89PNG')):
            name = f'{base}.{ext}'
            raw = (dest/name).read_bytes()
            assert len(raw)>500 and signature in raw[:2000]
            required.append(name)
    def read(path):
        return json.loads(path.read_text())
    selected = read(dest/'stage3_case_selection.json')
    assert all(v['selected'] is not None for v in selected.values())
    for bench in ('b2','homer'):
        summary = read(dest/'stage3_sensitivity_summary.json')[bench]
        assert set(map(float,summary['scales']))=={.5,.75,1.,1.25,1.5}
        for policy in ('joint','shuffled'):
            frames = dest/'frames'/bench/policy
            manifest = read(frames/'manifest.json')
            cumulative = 0.
            for entry in manifest['frames']:
                frame = read(frames/entry['state'])['frame']
                cumulative += frame['travel']+frame['inspection']+frame['question']
                assert cumulative==frame['total']==entry['total']
                assert (frames/entry['image']).read_bytes().startswith(b'\x89PNG')
            assert cumulative == manifest['scanned_cost']
    for case in ('representative','active_cross_room'):
        vh = dest/'vh_3d_replay'/case
        assert (vh/'init_graph.json').is_file() and (vh/'vh_bundle_manifest.json').is_file()
        for policy in ('srf','srf_shuffled','ecrom_hmm'):
            actions = (vh/f'actions_{policy}.txt').read_text()
            assert '[WALK]' in actions and '[FIND]' in actions and '[OPEN]' in actions
    required += [str(p.relative_to(dest)) for sub in ('frames','vh_3d_replay') for p in (dest/sub).rglob('*') if p.is_file()]
    def fingerprints():
        return {k:hashlib.sha256((dest/k).read_bytes()).hexdigest() for k in required}
    originals = fingerprints()
    published = read(dest/'stage3_figure_manifest.json')['files']
    assert published and all(originals[k] == value for k,value in published.items())
    shards = sorted((dest/'shards/test').rglob('*.json.gz'))
    saved = [gzip.decompress(p.read_bytes()) for p in shards]
    keep = shards[1].stat().st_mtime_ns
    for p in (shards[0],shards[-1]):
        p.unlink()
    launch(2)
    assert fingerprints()==originals
    assert [gzip.decompress(p.read_bytes()) for p in shards]==saved
    assert shards[1].stat().st_mtime_ns==keep


import numpy as np
import pytest

from latentworld import stage3_sensitivity as sensitivity
from latentworld.voi_query_planner import independent_belief, run_episode


def _stage3_b2_base():
    rooms = np.repeat(np.arange(4), 6)
    dist = np.full((25, 25), 5.25)
    dist[:24, :24] = np.where(rooms[:, None] == rooms, 3.5, 10.5)
    np.fill_diagonal(dist, 0.)
    return dist


def test_stage3_hub_edges_only_and_homer_floor_and_close_shortcuts():
    b2 = _stage3_b2_base()
    maps = sensitivity.scaled_distances("b2", b2)
    assert np.array_equal(maps[1.], b2)
    for s, dist in maps.items():
        assert (dist[0, 1], dist[0, 7], dist[24, 0]) == (3.5, 3.5 + 7*s, 1.75 + 3.5*s)
    # Sites 0 and 3 are floors. Sites 1 and 2 have a CLOSE shortcut.
    base = np.full((7, 7), np.inf)
    np.fill_diagonal(base, 0.)
    for i,j,d in ((0,4,0.), (1,4,1.75), (2,4,1.75), (3,5,0.), (1,2,1.5), (4,6,3.5), (5,6,3.5)):
        base[i,j] = base[j,i] = d
    for k in range(7):
        base = np.minimum(base, base[:, [k]] + base[[k], :])
    fp = dict(dist=base, hub_idx=6, num_receptacles=4, rec_rooms=["a", "a", "a", "b"],
              rec_labels=["floor-a", "desk", "cabinet", "floor-b", "center@a", "center@b", "hub"])
    homer = sensitivity.scaled_distances("homer", fp)
    assert np.array_equal(homer[1.], base)
    for s, dist in homer.items():
        assert dist[1,2] == 1.5 and dist[3,5] == 0.
        assert dist[6,3] == pytest.approx(3.5*s)
        assert dist[1,3] == pytest.approx(1.75 + 7*s)


def test_stage3_map_changes_actual_decision_with_fixed_threshold_and_archived_old_entropy():
    maps = sensitivity.scaled_distances("b2", _stage3_b2_base())
    support = np.array([[0, 6]])
    legal = np.zeros((1,24), bool)
    legal[0, support[0]] = True
    b = independent_belief(np.array([[.5,.5]]), support, support >= 0, 24, floor=0, legal_sites=legal)
    truth = np.array([6])
    val = sensitivity.validation_replay(b, truth, maps[1.])
    assert all(len(grid) == 15 for grid in val.values())
    ties = {rule: [[0, 2]]*15 for rule in sensitivity.GRIDS}
    lock = sensitivity.fit_thresholds([ties], locked_c6={"voi": 6, "entropy": .08})
    assert lock == {"voi": {"1": 1e5, "6": 6}, "entropy": {"1": 1e5, "6": .08}}
    rows = sensitivity.sensitivity_replay(b, b, truth, maps, lock, old_entropy_c6=.025)["scales"]
    assert rows["0.5"]["prices"]["6"]["raw_voi"]["asks"] == 0
    assert rows["1.5"]["prices"]["6"]["raw_voi"]["asks"] == 1
    for s, dist in maps.items():
        nominal = run_episode(b, truth, dist, 24, ask_cost=6)
        old = run_episode(b, truth, dist, 24, ask_cost=6, query_rule="entropy", threshold=.025)
        assert rows[str(s)]["prices"]["6"]["raw_voi"]["total_cost"] == nominal["total_cost"]
        assert rows[str(s)]["prices"]["6"]["old_entropy"]["total_cost"] == old["total_cost"]
        assert all(x["asks"] == 0 for x in rows[str(s)]["no_ask"].values())


def test_stage3_rate_plateaus_no_extrapolation_and_paired_reinterpolation():
    curve = np.array([[1.,20.], [.5,10.], [.5,4.], [0.,2.]])
    assert sensitivity.interpolate_walk(curve,.5) == 10.
    assert sensitivity.interpolate_walk(curve,.25) == 3.
    assert sensitivity.interpolate_walk(curve[1:],.6) is None
    with pytest.raises(ValueError, match="decrease"):
        sensitivity.interpolate_walk(curve[::-1],.5)

    def row(house):
        outcome = dict(found_all=True, asks=0, visits=1, travel_meters=2., total_cost=3.)
        arms = {"voi":outcome, "entropy":outcome, "raw_voi":outcome, "old_entropy":outcome}
        k = 4 if house == 1 else 10
        walk = (2.,8.) if house == 1 else (3.,10.)
        v = [[int(i < k), walk[int(i >= k)]] for i in range(15)]
        e = [[x,11.] for x,_ in v]
        data = dict(prices={"1":arms, "6":arms}, no_ask=dict(joint=outcome, shuffled=outcome),
                    grid=dict(voi=v, entropy=e))
        return dict(house=house, family="mixed", day=0, scales={str(s):data for s in sensitivity.SCALES})

    a, b = row(1), row(2)
    # Duplicating a seed/episode in one cluster must preserve equal final household weights.
    summary = sensitivity.summarize([a,a,b], "b2", replications=256, seed=13)
    assert summary["clusters"] == 2
    result = summary["scales"]["1.0"]["matched_rate"]["0.5"]
    # Isolation gives 5 and 6.5 metres. Pooled data give an exact-rate plateau at index 4.
    assert result["voi_walk"]["mean"] == pytest.approx(5.5)
    assert result["voi_walk"]["ci95"] == pytest.approx([5.,6.5])
    assert result["entropy_minus_voi_walk"]["mean"] == pytest.approx(5.5)
    assert result["entropy_minus_voi_walk"]["valid_reps"] == 256
    assert summary["scales"]["0.5"]["G_nav"]["ci95"] == [0.,0.]
    a["house"], b["house"] = "A", "A"
    a["day"], b["day"] = 1, 2
    homer = sensitivity.summarize([a,a,b], "homer", replications=256, seed=13)
    assert homer["clusters"] == 2 and homer["strata"] == {"A":2}
    assert homer["scales"]["1.0"]["matched_rate"] == summary["scales"]["1.0"]["matched_rate"]


def test_stage3_case_rules_weight_households_and_use_validation_cut():
    from latentworld.stage3_figures import select_b2_case, select_homer_case
    rows = []
    for house,gaps in ((1,[-1.,0.,1.]),(2,[4.,6.,8.]),(3,[8.,12.])):
        for step,gap in enumerate(gaps):
            rows.append(dict(house=house,step=step,seed=42,family="linked",timing="redraw",scale=1.,
                             common_first_miss=True,joint_cost=15.,shuffled_cost=15.+gap))
    rows.append(dict(rows[0],house=4,shuffled_cost=9000.,common_first_miss=False))
    rule = select_b2_case(rows[::-1])
    assert rule["median_household_mean"]==6. and rule["selected"]["house"]==2
    assert rule["selected"]["step"]==1
    assert select_b2_case([dict(rows[0],seed=41)])["selected"] is None
    h = dict(seed=42,scale=1.,household="B",episode_id=3,day=2,step=21,asks=0,
             sensor="native_closed",price=6.,initial_top1=.8)
    hrows = [h,dict(h,household="A",day=0,asks=1),dict(h,household="A",day=1,initial_top1=.79),
             dict(h,household="A",day=2),dict(h,household="A",day=3,initial_top1=.99)]
    chosen = select_homer_case(hrows[::-1],.8)
    assert chosen["selected"]["household"]=="A" and chosen["selected"]["day"]==2
    assert chosen["eligible"]==3 and chosen["unasked"]==4
    assert select_homer_case(hrows,1.)["selected"] is None


def test_stage3_frame_conservation_and_same_evidence_counterfactual():
    import numpy as np
    import pytest
    from latentworld.voi_query_planner import init_belief, run_episode
    from latentworld.stage3_figures import _case, trace_policy
    support = np.array([[0,1],[2,3]])
    legal = np.zeros((2,4),bool)
    legal[np.arange(2)[:,None],support] = True
    paired = np.tile([[0,0],[1,1]],(4,1))
    shuffled = np.tile([[0,0],[0,1],[1,0],[1,1]],(2,1))
    def belief(draws):
        return init_belief(draws,support,np.ones_like(support,bool),4,epsilon=.02,legal_sites=legal)
    joint, independent = belief(paired),belief(shuffled)
    d = np.ones((5,5))-np.eye(5)
    first = run_episode(joint,np.array([0,2]),d,4,ask_budget=0,return_trace=True)["trace"][0]["pos"]
    truth = np.where(support[:,0]==first,support[:,1],support[:,0])
    costs = [run_episode(b,truth,d,4,ask_budget=0)["total_cost"] for b in (joint,independent)]
    bundle = dict(joint=joint,shuffled=independent,truth=truth,hub=4,dist=d,sites=list("abcd"),
                  rooms=["main","main","study","study"],objects=["apple","book"])
    row = dict(house=7800000,step=10,joint_cost=costs[0],shuffled_cost=costs[1])
    with pytest.raises(ValueError,match="endpoint"):
        trace_policy(joint,truth,d,4,rule="none",price=0.,expected_cost=costs[0]+1.)
    audit = _case("b2",bundle,row)
    assert audit["first_visit"]["site"]==first and audit["first_visit"]["hits"]==[]
    assert not np.allclose(audit["first_visit"]["joint_after"],audit["first_visit"]["shuffled_after"])
    for name, expected in zip(("joint","shuffled"),costs):
        frames = audit[name]["frames"]
        assert frames[-1]["total"] == pytest.approx(expected)
        for index,frame in enumerate(frames):
            assert frame["total"]==pytest.approx(frame["travel_total"]+frame["inspection_total"]+frame["question_total"])
            assert frame["total"]==pytest.approx(sum(f["increment"] for f in frames[:index+1]))
            np.testing.assert_allclose(np.subtract(frame["after"],frame["before"]),frame["delta"])


def test_real_native_snapshot_alignment_if_available():
    """Check one released grid step and public node namespace without fitting or generating predictions."""
    import gzip
    from stage3_vh_export import DEFAULT_TEMPLATE, merge_native_frame, read_native_vh_frame
    data = ROOT.parent/'datasets/HOMER_PLUS'
    frozen = ROOT/'runs/stage1_gonogo_20261205/shards/native_closed/HouseholdA'
    if not (DEFAULT_TEMPLATE.is_file() and (frozen/'42/day_0.jsonl.gz').is_file() and data.exists()):
        pytest.skip('Optional native snapshot fixture unavailable')
    with gzip.open(frozen/'42/day_0.jsonl.gz','rt') as f:
        ep = json.loads(next(f))
    rec_ids = json.loads((frozen/'audit.json').read_text())['public_rec_ids']
    ep.update(public_rec_ids=rec_ids,truth=[rec_ids.index(v) for v in ep['truth']])
    first,frame,meta = read_native_vh_frame(data,ep)
    merged = merge_native_frame(json.loads(DEFAULT_TEMPLATE.read_text()),first,frame)
    present = {n['id'] for n in merged['nodes']}
    assert meta['raw_time']<=meta['grid_time']
    assert set(ep['query']).issubset(present)
    assert set(np.asarray(rec_ids)[ep['truth']]).issubset(present)
    assert len(merged['nodes']) > len(frame['nodes'])


def _stage3_vh_scene():
    def node(i, name, category='Objects', properties=(), states=()):
        return dict(id=i, class_name=name, category=category, properties=list(properties), states=list(states))

    def edge(i, j, relation):
        return dict(from_id=i, to_id=j, relation_type=relation)

    room = node(10, 'bathroom', 'Rooms')
    fridge = node(20, 'fridge', 'Furniture', ['CAN_OPEN'], ['CLOSED'])
    counter = node(30, 'bathroom_counter', 'Furniture', states=['CLOSED'])
    floor = node(40, 'floor', 'Floors')
    first = dict(nodes=[counter, fridge, room, node(101, 'mug'), node(102, 'plate'),
                        node(103, 'toothbrush'), node(104, 'book'), node(500, 'removed')],
                 edges=[])
    current = dict(nodes=first['nodes'][:-1], edges=[edge(20,10,'INSIDE'), edge(30,10,'INSIDE'),
                   edge(101,20,'INSIDE'), edge(102,20,'ON'), edge(103,30,'ON'), edge(104,10,'INSIDE'),
                   edge(103,20,'CLOSE')])
    template = dict(nodes=[node(500, 'unused_template_node'), node(20, 'wrong_template_class'), floor, room],
                    edges=[edge(500,10,'INSIDE'),edge(40,10,'INSIDE')])
    return template, first, current


def test_stage3_vh_merge_and_grounded_actions(tmp_path):
    import json
    import numpy as np
    import pytest
    from stage3_vh_export import METHODS, export_vh_case, merge_native_frame

    template, first, frame = _stage3_vh_scene()
    snapshot = json.dumps([template,first,frame])
    merged = merge_native_frame(template,first,frame)
    assert json.dumps([template,first,frame]) == snapshot
    assert [n['id'] for n in merged['nodes']] == [10,20,30,40,101,102,103,104]
    assert merged['nodes'][1]['class_name'] == 'fridge'
    assert merged['edges'] == frame['edges'] + [template['edges'][1]]
    template_path = tmp_path/'CustomScene2_graph.json'
    template_path.write_text(json.dumps(template))
    dist = 2 * (1 - np.eye(4))
    truth = np.array([0,0,1,2])
    task = dict(dist=dist, hub=3, public_rec_ids=[20,30,10], query=[101,102,103,104],truth=truth,
                household='HouseholdA', day=0, step=1, episode_id=3, seed=41)
    rows = {}
    for method, order in zip(METHODS, ([0,1,2],[1,0,2],[2,1,0])):
        found = np.zeros(4,dtype=bool)
        trace = []
        for i,pos in enumerate(order,1):
            found |= truth == pos
            trace.append(dict(action='visit',pos=pos,visits=i,travel_meters=2*i,found=found.tolist()))
        rows[method] = dict(asks=0,visits=3,travel_meters=6.,total_cost=9.,found_all=True,trace=trace)
    kw = dict(template_path=template_path,homer_root=None,task=task,policy_rows=rows,
              case_reason='synthetic',raw_override=(first,frame,dict(frame_index=2,raw_time=370.,grid_time=370.)))
    out = tmp_path/'bundle'
    manifest = export_vh_case(out,**kw)
    assert manifest == json.loads((out/'vh_bundle_manifest.json').read_text())
    assert manifest['scene_id'] == 1 and manifest['unity_tested'] is False
    assert manifest['frame']['frame_index'] == 2
    assert manifest['target_site_node_ids'] == [20,20,30,10]
    assert json.loads((out/'init_graph.json').read_text()) == merged
    for method in METHODS:
        script = (out/f'actions_{method}.txt').read_text().splitlines()
        assert len([s for s in script if s.startswith('[WALK]')]) == 3
        assert [s for s in script if s.startswith('[OPEN]')] == ['[OPEN] <fridge> (20)']
        assert sum(s.startswith('[FIND]') for s in script) == 4
        p = manifest['policies'][method]
        assert p['total_cost'] == 9 and p['inspection_fees'] == 3 and p['ask_fees'] == 0
        assert all(v['room_node_ids'] == [10] for v in p['visit_trace'])
    assert (out/'actions_srf.txt').read_text().splitlines()[:4] == [
        '[WALK] <fridge> (20)','[OPEN] <fridge> (20)','[FIND] <mug> (101)','[FIND] <plate> (102)']
    assert (out/'actions_srf_shuffled.txt').read_text().splitlines()[0] == '[WALK] <bathroom_counter> (30)'
    assert (out/'actions_baseline.txt').read_bytes() == (out/'actions_srf_shuffled.txt').read_bytes()
    assert not any('<char0>' in line for line in (out/'actions_srf.txt').read_text().splitlines())
    assert manifest['baseline_script'] == 'actions_baseline.txt' and manifest['baseline_method'] == 'srf_shuffled'
    rows['ecrom_hmm']['total_cost'] += .5
    with pytest.raises(ValueError,match='recorded cost'):
        export_vh_case(tmp_path/'bad', **kw)
    assert not (tmp_path/'bad').exists()


def test_stage3_vh_native_frame_tie_and_parent_guard(tmp_path):
    import json
    import numpy as np
    import pytest
    import torch
    from stage3_vh_export import read_native_vh_frame

    root = tmp_path/'HouseholdA'
    raw = root/'routines_test'/'000.json'
    pt = root/'processed_seqLM_coarse'/'test'/'000.pt'
    raw.parent.mkdir(parents=True)
    pt.parent.mkdir(parents=True)
    frames = [dict(nodes=[], edges=[], frame=i) for i in range(4)]
    raw.write_text(json.dumps(dict(times=[360.,370.,370.,381.],graphs=frames)))
    edges = torch.zeros((3,5,5))
    for i,j in enumerate([1,2,4,4,4]):
        edges[:,i,j] = 1.
    obj = dict(times=np.array([360.,370.,380.],np.float32), node_ids=[101,102,20,30,-1], edges=edges)
    torch.save(obj,pt)
    task = dict(household='HouseholdA',day=0,step=1,query=[101],truth=[0],public_rec_ids=[20,30])
    first, selected, provenance = read_native_vh_frame(tmp_path,task)
    assert first == frames[0] and selected == frames[2]
    assert provenance['frame_index'] == 2 and provenance['grid_time'] == provenance['raw_time'] == 370.
    with pytest.raises(ValueError,match='truth differs'):
        read_native_vh_frame(tmp_path,dict(task,truth=[1]))
    obj['edges'][1,1,:] = 0.
    obj['edges'][1,1,4] = 1.
    torch.save(obj,pt)
    with pytest.raises(ValueError,match='No static physical site'):
        read_native_vh_frame(tmp_path,task)
