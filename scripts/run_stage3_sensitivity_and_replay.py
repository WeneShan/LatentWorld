"""Stage 3. Replay frozen B2 and native-closed HOMER+ policies on five public maps."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import fcntl
from functools import lru_cache
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ['MPLBACKEND'] = 'Agg'
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'src')]
sys.path.append(str(ROOT/'.deps/discrete_flow'))

import numpy as np
import torch
import b2_stage2_source as frozen
from latentworld import stage3_sensitivity as scan
from latentworld.common import digest, read_json, write_json
from stage3_b2_source import B2Source, STAGE2_FILES, compare_outcome, compare_unit_scale
from stage3_smoke import smoke_tasks
from run_upgrade3_homer import verify_gpu_allocation

DEFAULT = ROOT/'runs/stage3_20261205'
HOMES = ('HouseholdA','HouseholdB','HouseholdC')
DATA = Path('/gpfs/work/cpt/jiachenhou23/datasets/HOMER_PLUS')
TEMPLATE = DATA.parent/'rail_tasksim_homer/example_graphs/CustomScene2_graph.json'


class Inputs:
    def __init__(self, args, device):
        self.device, self.smoke = device, args.cpu_smoke
        if self.smoke:
            self.seeds, self.bhomes, self.hhomes = [42], range(7900000,7900003), HOMES[:2]
            self.manifest = {'fixture':'Synthetic beliefs and public maps; the smoke ECROM trajectory '
                                       'uses an analytic product fixture.'}
        else:
            from stage3_homer_source import open_homer_source
            self.b2 = B2Source(args.source_run,args.stage2_run)
            self.homer = open_homer_source(args.stage1_run,cache_dir=args.homer_cache,homer_root=args.homer_root)
            self.seeds, self.bhomes, self.hhomes = self.b2.seeds, self.b2.houses, HOMES
            self.manifest = dict(b2=self.b2.source.manifest_sha256,stage2_files=STAGE2_FILES,
                b2_test_inputs=digest(self.b2.inputs),b2_inference_ids=self.b2.protocol['inference_ids'],
                homer=self.homer.manifest_sha256,homer_inputs=self.homer.input_sha256)

    @lru_cache(maxsize=1)
    def models(self, seed):
        return frozen.load_models(self.b2.source,seed,self.device)

    @lru_cache(maxsize=1)
    def household(self, house):
        from stage3_homer_source import load_homer_inputs
        return load_homer_inputs(self.homer,house)

    def groups(self,bench):
        if bench=='b2':
            return [(h,s) for s in self.seeds for h in self.bhomes]
        return [(h,s) for h in self.hhomes for s in self.seeds]

    def days(self,bench):
        return range(1 if bench=='b2' else (2 if self.smoke else 10))

    def count(self,bench,split):
        if self.smoke:
            return 4 if bench=='b2' else 2
        return 6 if bench=='b2' else (9 if split=='val' else 18)

    def batches(self,bench,house,seed,split,days):
        if self.smoke:
            for day in days:
                yield day,list(smoke_tasks(bench,house,day,split))
        elif bench=='b2':
            with torch.backends.cudnn.flags(enabled=True,benchmark=False,deterministic=True,
                                            allow_tf32=torch.backends.cudnn.allow_tf32):
                yield 0,self.b2.bundle(seed,house,self.models(seed),self.device)
        else:
            from stage3_homer_source import iter_homer_days
            data = self.household(house)
            fp = data['floorplan']
            names = dict(zip(data['object_node_ids'],data['object_names']))
            for day in iter_homer_days(self.homer,data,seed,split,self.device,days=days):
                batch = []
                for ep in day['episodes']:
                    task = dict(benchmark='homer',house=house,day=ep['day'],step=ep['step'],
                                episode_id=ep['episode_id'],seed=seed,family=ep['family'],
                                joint=ep['beliefs']['srf'],shuffled=ep['beliefs']['srf_shuffled'],
                                truth=ep['truth'],floorplan=fp,hub=fp['hub_idx'],rooms=fp['rec_rooms'],
                                sites=fp['rec_labels'][:fp['num_receptacles']],objects=[names[j] for j in ep['query']],
                                query_ids=ep['query'],site_ids=data['public_rec_ids'],draws_sha256=ep['draws_sha256'])
                    if split=='test':
                        task['stage1'] = ep
                        task['active'] = ep['active_motion']
                    batch.append(task)
                yield day['day'],batch


def checked_shard(path, key, count):
    shard = read_json(path)
    rows = shard['rows']
    if shard['key']!=key or len(rows)!=count or shard['checksum']!=digest(rows):
        raise ValueError(f'Incomplete or incompatible Stage 3 shard at {path}')
    return rows


def case_row(task, cell, top1):
    joint = cell['no_ask']['joint']
    shuffled = cell['no_ask']['shuffled']
    common = dict(seed=task['seed'],step=task['step'],scale=1.,shuffled_cost=shuffled['total_cost'])
    if task['benchmark']=='b2':
        return dict(**common,house=task['house'],family=task['family'],timing=task['timing'],
                    common_first_miss=not np.any(task['truth']==joint['first_site']),joint_cost=joint['total_cost'])
    paid = cell['prices']['6']['raw_voi']
    return dict(**common,household=task['house'],day=task['day'],episode_id=task['episode_id'],sensor='native_closed',
                price=6,asks=paid['asks'],initial_top1=top1,joint_cost=paid['total_cost'],
                joint_noask_cost=joint['total_cost'],active=task.get('active',False),
                spans_rooms=len({task['rooms'][x] for x in task['truth']})>1,
                noask_walk_gain=shuffled['travel_meters']-joint['travel_meters'])


def replay(tasks,split,settings,path,key):
    rows = []
    maps = scan.scaled_distances(tasks[0]['benchmark'],tasks[0]['floorplan'])
    for task in tasks:
        bench = task['benchmark']
        if 'stage1' in task:
            from stage3_homer_source import verify_homer_episode
            verify_homer_episode(task['stage1'])
        nominal = task['floorplan'] if bench=='b2' else task['floorplan']['dist']
        if not np.array_equal(nominal,maps[1.]):
            raise ValueError('Public geometry changed within a household batch')
        joint,truth = task['joint'],task['truth']
        row = {k:task[k] for k in ('house','day','step','seed','episode_id','family','timing','benchmark') if k in task}
        row.update(draws_sha256=task['draws_sha256'],initial_top1=float(joint.marginals().max(axis=1).mean()))
        if split=='val':
            row['grid'] = scan.validation_replay(joint,truth,maps[1.])
        else:
            row.update(scan.sensitivity_replay(joint,task['shuffled'],truth,maps,settings['thresholds'],
                                               old_entropy_c6=settings.get('old_entropy_c6')))
            cell = row['scales']['1.0']
            if 'reference' in task:
                compare_unit_scale(cell,task['reference'],truth)
            if 'stage1' in task:
                archive = task['stage1']['archive']
                compare_outcome(cell['no_ask']['joint'],archive['srf']['no_ask'])
                compare_outcome(cell['no_ask']['shuffled'],archive['srf_shuffled']['no_ask'])
                compare_outcome(cell['prices']['6']['raw_voi'],archive['srf']['paid']['6'])
                compare_outcome(cell['prices']['6']['old_entropy'],archive['slate_entropy']['paid']['6'])
            row['source_check'] = ('Stage 2 draw hashes and s=1 actions' if 'reference' in task else
                                   'Stage 1 forecasts and s=1 actions' if 'stage1' in task else 'CPU fixture')
            row['case'] = case_row(task,cell,row['initial_top1'])
        rows.append(row)
    write_json(path,dict(key=key,checksum=digest(rows),rows=rows))


def group_key(bench,house,seed):
    return str(seed) if bench=='b2' else f'{house}/{seed}'


def scan_split(run,inp,bench,split,identity,pool,workers,locks=None):
    paths,pending = [],deque()
    count = inp.count(bench,split)
    def finish():
        future,path,key = pending.popleft()
        future.result()
        checked_shard(path,key,count)
    for house,seed in inp.groups(bench):
        settings = locks[bench][group_key(bench,house,seed)] if locks else None
        missing = {}
        for day in inp.days(bench):
            path = run/'shards'/split/bench/str(seed)/str(house)/f'{day}.json.gz'
            key = digest([identity,bench,split,seed,house,day,settings])
            paths.append((path,key))
            if path.exists():
                checked_shard(path,key,count)
            else:
                missing[day] = path,key
        if not missing:
            continue
        for day,tasks in inp.batches(bench,house,seed,split,tuple(missing)):
            path,key = missing.pop(day)
            if len(tasks)!=count:
                raise ValueError('Incomplete Stage 3 input batch')
            args = (tasks,split,settings,path,key)
            if pool is None:
                replay(*args)
            else:
                pending.append((pool.submit(replay,*args),path,key))
                if len(pending)>=workers*2:
                    finish()
        if missing:
            raise ValueError('Missing requested days')
    while pending:
        finish()
    return [r for path,key in paths for r in checked_shard(path,key,count)]


def fit_locks(run,inp,key,pool,workers):
    path = run/'stage3_validation_locks.json'
    if path.exists():
        v = read_json(path)
        if v['key']!=key or digest(v['locks'])!=v['checksum']:
            raise ValueError('Invalid validation lock')
        return v['locks']
    locks = {'b2':{},'homer':{}}
    if inp.smoke:
        rows = scan_split(run,inp,'b2','val',key,pool,workers)
        locks['b2']['42'] = dict(thresholds=scan.fit_thresholds([r['grid'] for r in rows],
                                         locked_c6={'voi':6,'entropy':.25}),validation_tasks=len(rows))
    else:
        for seed in inp.seeds:
            locks['b2'][str(seed)] = dict(thresholds=inp.b2.validation(seed),validation_tasks=288)
    rows = scan_split(run,inp,'homer','val',key,pool,workers)
    confidences = [r['initial_top1'] for r in rows if r['seed']==42]
    locks['homer_q75'] = float(np.quantile(confidences,.75,method='linear'))
    locks['homer_q75_validation_count'] = len(confidences)
    for house,seed in inp.groups('homer'):
        grid = [r['grid'] for r in rows if r['house']==house and r['seed']==seed]
        old = .2 if inp.smoke else inp.homer.locks[house][seed]['thresholds']['6']
        locks['homer'][group_key('homer',house,seed)] = dict(thresholds=scan.fit_thresholds(grid),
                                                             old_entropy_c6=old,validation_tasks=len(grid))
    write_json(path,dict(key=key,checksum=digest(locks),locks=locks))
    return locks


def resolve_case(inp,bench,chosen,rows):
    if chosen is None:
        return None
    house = chosen['house'] if bench=='b2' else chosen['household']
    day,seed = chosen.get('day',0),chosen['seed']
    def matches(task):
        return (task['house']==house and task['seed']==seed and task['step']==chosen['step'] and
                (bench=='b2' or (task['day']==day and task['episode_id']==chosen['episode_id'])))
    archived, = [r for r in rows if matches(r)]
    task, = [t for _,batch in inp.batches(bench,house,seed,'test',(day,)) for t in batch if matches(t)]
    if task['draws_sha256'] != archived['draws_sha256']:
        raise ValueError('Selected task draws differ from the scan')
    task['dist'] = scan.scaled_distances(bench,task['floorplan'])[1.]
    return task


def choose_motion_case(rows):
    """Descriptive extreme example. Do not use the selected gap as a population estimate."""
    eligible = [r['case'] for r in rows if r['seed']==42 and r['case']['active'] and
                r['case']['spans_rooms'] and r['case']['noask_walk_gain']>0]
    winner = min(eligible,key=lambda c:(-c['noask_walk_gain'],c['household'],c['day'],c['episode_id']),default=None)
    return dict(rule='Seed 42, nominal map, at least one queried object moved since the preceding grid step, '
                     'true target sites span multiple rooms, positive no-question walking gain. Maximum '
                     'shuffled minus SRF walking metres; ties by household/day/episode.',eligible=len(eligible),
                selected=winner,interpretation='Descriptive maximum among eligible held-out tasks.')


def mock_graphs(task):
    truth = task['truth']
    site_ids = [100+i for i in range(len(task['sites']))]
    obj_ids = [200+i for i in range(len(truth))]
    def node(i,name,props=(),states=()):
        return dict(id=i,class_name=name,category='Objects',properties=list(props),states=list(states),
                    bounding_box=None,obj_transform=None,prefab_name=name)
    sites = [node(i,'cabinet',['CAN_OPEN'],['CLOSED']) for i in site_ids]
    objects = [node(i,'book') for i in obj_ids]
    edges = [dict(from_id=i,to_id=site_ids[s],relation_type='INSIDE') for i,s in zip(obj_ids,truth)]
    frame = dict(nodes=sites+objects,edges=edges)
    template = dict(nodes=sites+[node(310,'wall')],edges=[dict(from_id=310,to_id=site_ids[0],relation_type='CLOSE')])
    return template,frame,site_ids,obj_ids


def export_vh(run,inp,template,rows,cases,homer_bundle):
    from stage3_vh_export import export_vh_case
    from latentworld.voi_query_planner import run_episode, independent_belief
    destination = run/'vh_3d_replay'
    exported = {}
    for label,selection in cases.items():
        chosen = selection['selected']
        if chosen is None:
            exported[label] = dict(status='no eligible episode')
            continue
        task = homer_bundle if label=='representative' else resolve_case(inp,'homer',chosen,rows)
        if inp.smoke:
            demo,frame,site_ids,obj_ids = mock_graphs(task)
            template = run/'fixture/CustomScene2_graph.json'
            write_json(template,demo)
            marginal = task['joint'].marginals()
            supp = np.broadcast_to(np.arange(len(site_ids)),marginal.shape)
            beliefs = dict(srf=task['joint'],srf_shuffled=task['shuffled'],
                 ecrom_hmm=independent_belief(marginal,supp,np.ones_like(supp,bool),len(site_ids),floor=0))
            ep = dict(household=chosen['household'],day=chosen['day'],step=chosen['step'],episode_id=chosen['episode_id'],
                      seed=42,query=obj_ids,public_rec_ids=site_ids,truth=task['truth'],
                      truth_nodes=[site_ids[x] for x in task['truth']],dist=task['dist'],hub=task['hub'],
                      draws_sha256=task['draws_sha256'])
            extra = dict(raw_override=(frame,frame,dict(fixture=True,frame_index=0,
                               grid_time=chosen['step']*10,raw_time=chosen['step']*10)))
        else:
            ep = task['stage1']
            beliefs = ep['beliefs']
            extra = {}
        policies = {}
        for name in ('srf','srf_shuffled','ecrom_hmm'):
            policies[name] = run_episode(beliefs[name],task['truth'],task['dist'],task['hub'],
                                         ask_budget=0,return_trace=True)
            if not inp.smoke:
                compare_cost = ep['archive'][name]['no_ask']['total_cost']
            else:
                compare_cost = {'srf':chosen['joint_noask_cost'],'srf_shuffled':chosen['shuffled_cost']}.get(name)
            if compare_cost is not None and not np.isclose(policies[name]['total_cost'],compare_cost,rtol=0,atol=1e-9):
                raise ValueError(f'VirtualHome trajectory differs from source at {label}/{name}')
        export_vh_case(destination/label,template_path=template,homer_root=None if inp.smoke else inp.homer.homer_root,
                       task=ep,policy_rows=policies,case_reason=selection['rule'],**extra)
        exported[label] = dict(status='exported',household=chosen['household'],day=chosen['day'],
                               step=chosen['step'],episode_id=chosen['episode_id'],seed=chosen['seed'])
    write_json(destination/'index.json',exported)
    return exported


def markdown(run,summary,selections,smoke,vh):
    def fmt(x):
        if x['mean'] is None:
            return 'outside common support'
        ci = x['ci95']
        return f"{x['mean']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]" if ci is not None else f"{x['mean']:.3f} (CI unavailable)"
    lines = ['# Stage 3 public topology sensitivity','',
             'Isolated synthetic CPU smoke.' if smoke else 'Frozen B2 households and native-closed HOMER+ test days.',
             '', 'Only hub–room edges scale. Each inspection costs one equivalent metre. Validation-selected '
             'thresholds transfer unchanged from the original geometry.', '',
             '| Benchmark | Scale | Navigation gain | Net calibrated VoI, c=1 | Net calibrated VoI, c=6 | '
             'Entropy minus VoI walk at 25% | At 50% |','|---|---:|---:|---:|---:|---:|---:|']
    for bench in ('b2','homer'):
        for s,cell in summary[bench]['scales'].items():
            net = [cell['prices'][p]['no_ask_minus_paid']['voi']['total_cost'] for p in ('1','6')]
            matched = [cell['matched_rate'][r]['entropy_minus_voi_walk'] for r in ('0.25','0.5')]
            lines.append(f'| {bench} | {s} | '+' | '.join(fmt(x) for x in (cell['G_nav'],*net,*matched))+' |')
    lines += ['', 'Pointwise paired 95% intervals resample B2 homes within family or HOMER+ days within household. '
              'Matched-rate interpolation is repeated inside each paired bootstrap. The JSON summary includes '
              'travel, inspections and question fees for the calibrated and original c=6 policies.',
              '', '## Selected episodes','']
    for bench,case in selections.items():
        c = case['selected']
        lines.append('- '+bench+' — '+('no eligible episode' if c is None else ', '.join(
            f'{k}={c[k]}' for k in ('house','household','day','step','episode_id','seed') if k in c)))
    lines += ['', 'Schematic Public-Topology Coordinates. Frame manifests contain the metric costs, observations '
              'and updated probabilities. The maximum-gain VirtualHome illustration is selected by outcome.',
              '',f'VirtualHome export status: {vh}.']
    tmp = run/'stage3_report.md.tmp'
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(run/'stage3_report.md')


def verify_frames(run,selections):
    """Check the actual files on disk, including terminal costs against the selected scan rows."""
    hashes = {}
    for bench in ('b2','homer'):
        case = selections[bench]['selected']
        if case is None:
            continue
        for policy in ('joint','shuffled'):
            folder = run/'frames'/bench/policy
            manifest = read_json(folder/'manifest.json')
            cost = 0.
            for i,entry in enumerate(manifest['frames']):
                frame = read_json(folder/entry['state'])['frame']
                cost += frame['travel'] + frame['inspection'] + frame['question']
                if entry['index']!=i or not np.allclose([entry['total'],frame['total']],cost,rtol=0,atol=1e-9):
                    raise ValueError(f'Frame ledger mismatch at {bench}/{policy}/{i}')
                with (folder/entry['image']).open('rb') as f:
                    if f.read(8)!=b'\x89PNG\r\n\x1a\n':
                        raise ValueError('Missing PNG frame')
            if not manifest['frames'] or not np.allclose([manifest['scanned_cost'],case[policy+'_cost']],
                                                        cost,rtol=0,atol=1e-9):
                raise ValueError(f'Final physical cost mismatch at {bench}/{policy}')
            hashes[f'{bench}/{policy}'] = frozen._sha(folder/'manifest.json')
    return hashes


def figure_hashes(run, cases):
    """Inventory every expected vector, preview, frame and ledger in a published case set."""
    files = []
    selected = [b for b in ('b2','homer') if cases[b]['selected'] is not None]
    bases = [f'stage3_{bench}_case' for bench in selected]
    if len(selected)==2:
        bases.append('stage3_overview_figure')
    for base in bases:
        files.extend(run/f'{base}.{ext}' for ext in ('pdf','svg','png'))
    for bench in selected:
        folder = run/'frames'/bench
        files.append(folder/'trace.json')
        for method in ('joint','shuffled'):
            path = folder/method/'manifest.json'
            files.append(path)
            for f in read_json(path)['frames']:
                files.extend(path.parent/f[key] for key in ('state','image'))
    return {str(p.relative_to(run)):frozen._sha(p) for p in files}


def publish_figures(run, inp, cases, tests, identity):
    from latentworld.stage3_figures import publish_case_figures
    # Committed figures are immutable outputs of the selected draws and costs.
    # Re-render only if selection changed or a published file is missing/damaged.
    marker = run/'stage3_figure_manifest.json'
    key = digest([identity,cases])
    homer = resolve_case(inp,'homer',cases['homer']['selected'],tests['homer'])
    if marker.exists():
        try:
            saved = read_json(marker)
            if saved['key']==key and saved['files']==figure_hashes(run,cases):
                return homer
        except (OSError, ValueError, KeyError, TypeError):
            pass
    b2 = resolve_case(inp,'b2',cases['b2']['selected'],tests['b2'])
    publish_case_figures(run,b2,homer,cases['b2'],cases['homer'])
    verify_frames(run,cases)
    write_json(marker,dict(key=key,files=figure_hashes(run,cases)))
    return homer


def experiment(args,run,device):
    from latentworld.stage3_figures import select_b2_case, select_homer_case
    inp = Inputs(args,device)
    files = [Path(__file__),ROOT/'scripts/stage3_homer_source.py',ROOT/'scripts/stage3_b2_source.py',
             ROOT/'scripts/stage3_smoke.py',ROOT/'scripts/stage3_vh_export.py',ROOT/'src/latentworld/stage3_sensitivity.py',
             ROOT/'src/latentworld/stage3_figures.py',ROOT/'src/latentworld/voi_query_planner.py',
             ROOT/'scripts/b2_stage2_source.py',ROOT/'scripts/run_homer_interactive_srf.py']
    template = args.vh_template
    do_vh = inp.smoke or template.is_file()
    spec = dict(smoke=inp.smoke,sources=inp.manifest,code={p.name:frozen._sha(p) for p in files},
                scales=list(scan.SCALES),hub_to_room_m='3.5 * scale',inspect_cost=1,prices=[1,6],
                validation='All thresholds at s=1; higher threshold among minimum-cost ties. '
                           'B2 c6 reuses Stage 2. HOMER retains original raw VoI and entropy c6.',
                confidence_cut='linear empirical Q75 of seed 42 validation episode average marginal max, pooled by episode',
                cases='B2 eligible median household then nearest gap. HOMER first qualifying raw c6 row.',
                vh_template='synthetic smoke' if inp.smoke else (frozen._sha(template) if do_vh else None),
                replications=64 if inp.smoke else 10000,coordinate_system='Schematic Public-Topology Coordinates',
                versions={'torch':str(torch.__version__),'numpy':np.__version__,'cuda':torch.version.cuda,
                          'device':'cpu' if inp.smoke else torch.cuda.get_device_name(device)})
    key = digest(spec)
    path = run/'stage3_protocol.json'
    if path.exists() and read_json(path)['identity']!=key:
        raise ValueError('Existing replay has incompatible code, source or runtime')
    if not path.exists():
        write_json(path,dict(identity=key,**spec))
    pool = ProcessPoolExecutor(max_workers=args.eval_workers,mp_context=mp.get_context('spawn')) if args.eval_workers>1 else None
    try:
        locks = fit_locks(run,inp,key,pool,args.eval_workers)
        if not inp.smoke:
            inp.b2.load_test_reference()
        tests = {b:scan_split(run,inp,b,'test',key,pool,args.eval_workers,locks) for b in ('b2','homer')}
    finally:
        if pool is not None:
            pool.shutdown(wait=True,cancel_futures=True)
    results = {b:scan.summarize(rows,b,replications=spec['replications']) for b,rows in tests.items()}
    write_json(run/'stage3_sensitivity_summary.json',results)
    cases = dict(b2=select_b2_case([r['case'] for r in tests['b2']]),
                 homer=select_homer_case([r['case'] for r in tests['homer']],locks['homer_q75']))
    homer = publish_figures(run,inp,cases,tests,key)
    frame_hashes = verify_frames(run,cases)
    cases['homer_motion'] = choose_motion_case(tests['homer'])
    write_json(run/'stage3_case_selection.json',cases)
    vh = export_vh(run,inp,template,tests['homer'],{'representative':cases['homer'],
                   'active_cross_room':cases['homer_motion']},homer) if do_vh else 'scene template absent'
    markdown(run,results,cases,inp.smoke,vh)
    write_json(path,dict(identity=key,**spec,validation_sha256=digest(locks),vh_exports=vh,frame_manifests=frame_hashes,
                         verified_tasks={b:len(rows) for b,rows in tests.items()}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path)
    parser.add_argument('--source-run',type=Path,default=frozen.DEFAULT_SOURCE)
    parser.add_argument('--stage2-run',type=Path,default=ROOT/'runs/b2_stage2_20261205')
    parser.add_argument('--stage1-run',type=Path,default=ROOT/'runs/stage1_gonogo_20261205')
    parser.add_argument('--homer-root',type=Path,default=DATA)
    parser.add_argument('--homer-cache',type=Path,default=ROOT/'runs/stage1_native_cache')
    parser.add_argument('--vh-template',type=Path,default=TEMPLATE)
    parser.add_argument('--cpu-smoke',action='store_true')
    parser.add_argument('--eval-workers',type=int,default=1)
    args = parser.parse_args(argv)
    run = (args.run or (DEFAULT.with_name(DEFAULT.name+'_smoke') if args.cpu_smoke else DEFAULT)).resolve()
    protected = (args.source_run,args.stage2_run,args.stage1_run,args.homer_cache,args.homer_root,
                 ROOT/'runs/b2_mrf_q12_20261205',ROOT/'src',ROOT/'scripts',ROOT/'tests',ROOT/'.git')
    if args.eval_workers<1 or any(run==p.resolve() or run in p.resolve().parents or p.resolve() in run.parents
                                 for p in protected) or (args.cpu_smoke and run==DEFAULT):
        parser.error('Choose a separate Stage 3 output directory and a positive worker count')
    marker = run/'.stage3-owned'
    if run.exists() and any(run.iterdir()) and (not marker.is_file() or marker.read_text()!='Stage 3\n'):
        parser.error('Existing nonempty directory is not a Stage 3 run')
    device = torch.device('cpu') if args.cpu_smoke else verify_gpu_allocation()
    torch.set_num_threads(1)
    run.mkdir(parents=True,exist_ok=True)
    if not marker.exists():
        marker.write_text('Stage 3\n')
    with (run/'.stage3.lock').open('a') as fd, tempfile.TemporaryDirectory(prefix='stage3-mpl-') as cache:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        os.environ['MPLCONFIGDIR'] = cache
        experiment(args,run,device)


if __name__=='__main__':
    main()
